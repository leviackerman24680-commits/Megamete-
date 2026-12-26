import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json({ limit: "50mb" }));

  // Handle malformed JSON payloads cleanly with JSON instead of HTML stack traces
  app.use((err: any, _req: express.Request, res: express.Response, next: express.NextFunction) => {
    if (err && err.type === "entity.parse.failed") {
      return res.status(400).json({
        error: {
          message: "El cuerpo de la solicitud no es un JSON válido.",
          code: 400,
          status: "INVALID_ARGUMENT"
        }
      });
    }
    if (err && err.type === "entity.too.large") {
      return res.status(413).json({
        error: {
          message: "La solicitud supera el tamaño máximo permitido.",
          code: 413,
          status: "PAYLOAD_TOO_LARGE"
        }
      });
    }
    next(err);
  });

  // Safe HTTP status helper
  const toHttpStatus = (raw: unknown): number => {
    const code = Number(raw);
    return Number.isInteger(code) && code >= 400 && code <= 599 ? code : 500;
  };

  // Race helper so upstream API calls never hang forever
  const withTimeout = <T,>(promise: Promise<T>, timeoutMs: number, label: string): Promise<T> => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timeoutPromise = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        const err: any = new Error(`Tiempo de espera agotado en ${label} (${Math.round(timeoutMs / 1000)}s).`);
        err.status = 504;
        err.statusText = "GATEWAY_TIMEOUT";
        reject(err);
      }, timeoutMs);
    });
    return Promise.race([promise, timeoutPromise]).finally(() => {
      if (timer) clearTimeout(timer);
    });
  };

  const toFriendlyErrorMessage = (error: any, status: number): string => {
    const rawMsg = error?.message || String(error);
    if (status === 429) return "Se alcanzó temporalmente el límite de solicitudes. Espera unos segundos e inténtalo de nuevo.";
    if (status === 503) return "El servicio de IA está saturado o no disponible temporalmente. Reintenta en un momento.";
    if (status === 504) return rawMsg;
    return rawMsg;
  };

  // Health check endpoint (never exposes secrets)
  app.get("/api/health", (_req, res) => {
    res.json({
      status: "ok",
      apiConfigured: Boolean(process.env.GEMINI_API_KEY),
      uptimeSec: Math.round(process.uptime())
    });
  });

  // Cache SDK client per API key to avoid per-request allocation overhead
  let cachedClient: { key: string; client: GoogleGenAI } | null = null;
  const getClient = (apiKey: string) => {
    if (!cachedClient || cachedClient.key !== apiKey) {
      cachedClient = {
        key: apiKey,
        client: new GoogleGenAI({
          apiKey,
          httpOptions: {
            headers: {
              'User-Agent': 'aistudio-build',
            }
          }
        })
      };
    }
    return cachedClient.client;
  };

  // Normalize conversation contents so Gemini never rejects starting with model or consecutive same-role turns
  const normalizeContents = (rawContents: any): any => {
    if (typeof rawContents === "string") return rawContents;
    if (!Array.isArray(rawContents)) return rawContents;

    const merged: { role: string; parts: any[] }[] = [];
    for (const item of rawContents) {
      if (!item || typeof item !== "object") continue;
      const role = item.role === "model" ? "model" : "user";
      const parts = Array.isArray(item.parts)
        ? item.parts.filter((p: any) => p && (typeof p.text === "string" ? p.text.trim().length > 0 : Boolean(p.inlineData)))
        : [];
      if (parts.length === 0) continue;

      if (merged.length > 0 && merged[merged.length - 1].role === role) {
        merged[merged.length - 1].parts.push(...parts);
      } else {
        merged.push({ role, parts });
      }
    }

    // Drop leading model turns (Gemini requires conversation to start with a user turn)
    while (merged.length > 0 && merged[0].role === "model") {
      merged.shift();
    }

    return merged.length > 0 ? merged : rawContents;
  };

  const extractResponseText = (response: any): string => {
    if (typeof response?.text === "string" && response.text.trim().length > 0) {
      return response.text;
    }
    const parts = response?.candidates?.[0]?.content?.parts;
    if (Array.isArray(parts)) {
      const joined = parts
        .map((p: any) => (typeof p?.text === "string" ? p.text : ""))
        .filter(Boolean)
        .join("\n")
        .trim();
      if (joined) return joined;
    }
    return "";
  };

  // Brief cooldown when search grounding returns 429 quota exceeded so replies stay instant
  let searchToolCooldownUntil = 0;

  // Server API Routes

  // Proxy endpoint for generateContent with input validation, timeouts, and fast reliable model fallbacks
  app.post("/api/generate-content", async (req, res) => {
    // Use res.on('close') instead of req.on('close'): in Node 18+/22 req 'close' fires as soon as POST body is read!
    let clientDisconnected = false;
    res.on("close", () => {
      if (!res.writableEnded) {
        clientDisconnected = true;
      }
    });

    try {
      const currentApiKey = process.env.GEMINI_API_KEY;
      if (!currentApiKey) {
        return res.status(503).json({
          error: {
            message: "La variable GEMINI_API_KEY no está configurada en la plataforma.",
            code: 503,
            status: "SERVICE_UNAVAILABLE"
          }
        });
      }

      const { model, contents, config } = req.body ?? {};
      const hasValidContents =
        (Array.isArray(contents) && contents.length > 0) ||
        (typeof contents === "string" && contents.trim().length > 0);
      if (!hasValidContents) {
        return res.status(400).json({
          error: {
            message: "El campo 'contents' es requerido y no puede estar vacío.",
            code: 400,
            status: "INVALID_ARGUMENT"
          }
        });
      }

      const normalizedContents = normalizeContents(contents);

      // Allow only known safe generation config fields
      const safeConfig: Record<string, any> = {};
      if (config && typeof config === "object") {
        if (typeof config.systemInstruction === "string") safeConfig.systemInstruction = config.systemInstruction;
        if (typeof config.maxOutputTokens === "number") {
          safeConfig.maxOutputTokens = Math.min(16384, Math.max(64, Math.floor(config.maxOutputTokens)));
        }
        if (typeof config.temperature === "number") {
          safeConfig.temperature = Math.min(2, Math.max(0, config.temperature));
        }
        if (typeof config.topP === "number") safeConfig.topP = config.topP;
        if (Array.isArray(config.tools) && Date.now() >= searchToolCooldownUntil) {
          safeConfig.tools = config.tools;
        }
      }

      const client = getClient(currentApiKey);

      const requestedModel = typeof model === "string" && model.trim() ? model.trim() : "gemini-3.5-flash-lite";
      // Prioritize fast, reliably responding models first so chats never hang waiting on stalled endpoints
      const modelQueue = [
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash",
        requestedModel,
        "gemini-4-hydrogen",
        "gemini-helium"
      ];
      const uniqueModelQueue = Array.from(new Set(modelQueue));

      let lastError: any = null;
      for (const targetModel of uniqueModelQueue) {
        if (res.writableEnded || clientDisconnected) return;

        // Try with requested tools first (when enabled and not on quota cooldown)
        if (safeConfig.tools && Date.now() >= searchToolCooldownUntil) {
          try {
            const responseWithTools = await withTimeout(
              client.models.generateContent({
                model: targetModel,
                contents: normalizedContents,
                config: safeConfig
              }),
              10000,
              `${targetModel} (tools)`
            );

            if (res.writableEnded || clientDisconnected) return;
            const textWithTools = extractResponseText(responseWithTools);
            if (textWithTools) {
              return res.json({
                text: textWithTools,
                candidates: responseWithTools.candidates,
                usageMetadata: responseWithTools.usageMetadata,
                groundingMetadata: responseWithTools.candidates?.[0]?.groundingMetadata,
                modelUsed: targetModel
              });
            }
          } catch (errTools: any) {
            const status = Number(errTools?.status || errTools?.statusCode || errTools?.error?.code);
            if (status === 429) {
              searchToolCooldownUntil = Date.now() + 5 * 60 * 1000;
            }
            console.warn(`Error con tools en ${targetModel} (${status || errTools?.message}). Reintentando sin tools...`);
          }
        }

        if (res.writableEnded || clientDisconnected) return;

        try {
          const { tools: _dropped, ...configWithoutTools } = safeConfig;
          const timeoutMs = targetModel === "gemini-3.5-flash-lite" || targetModel === "gemini-2.5-flash" ? 20000 : 10000;
          const response = await withTimeout(
            client.models.generateContent({
              model: targetModel,
              contents: normalizedContents,
              config: Object.keys(configWithoutTools).length > 0 ? configWithoutTools : undefined
            }),
            timeoutMs,
            targetModel
          );

          if (res.writableEnded || clientDisconnected) return;
          const textOutput = extractResponseText(response);
          if (!textOutput) {
            lastError = new Error(`El modelo ${targetModel} devolvió una respuesta vacía.`);
            console.warn(`Respuesta vacía de ${targetModel}, intentando siguiente modelo...`);
            continue;
          }

          return res.json({
            text: textOutput,
            candidates: response.candidates,
            usageMetadata: response.usageMetadata,
            groundingMetadata: response.candidates?.[0]?.groundingMetadata,
            modelUsed: targetModel
          });
        } catch (error: any) {
          lastError = error;
          if (clientDisconnected) return;
          const status = error?.status || error?.statusCode || error?.error?.code;
          console.warn(`Error de modelo ${targetModel} (estado ${status}). Intentando fallback...`, error?.message);
        }
      }
      throw lastError || new Error("Todos los modelos fallaron.");
    } catch (error: any) {
      if (clientDisconnected || res.writableEnded) return;
      const status = toHttpStatus(error?.status || error?.statusCode || error?.error?.code);
      console.error("Error server-side /api/generate-content:", error);
      res.status(status).json({
        error: {
          message: toFriendlyErrorMessage(error, status),
          code: status,
          status: error?.statusText || "INTERNAL_SERVER_ERROR"
        }
      });
    }
  });

  // Proxy endpoint for generateImages with validation, timeout, and fallbacks
  app.post("/api/generate-images", async (req, res) => {
    let clientDisconnected = false;
    res.on("close", () => {
      if (!res.writableEnded) {
        clientDisconnected = true;
      }
    });

    try {
      const currentApiKey = process.env.GEMINI_API_KEY;
      if (!currentApiKey) {
        return res.status(503).json({
          error: {
            message: "La variable GEMINI_API_KEY no está configurada en la plataforma.",
            code: 503,
            status: "SERVICE_UNAVAILABLE"
          }
        });
      }

      const { model, prompt, config } = req.body ?? {};
      if (typeof prompt !== "string" || !prompt.trim()) {
        return res.status(400).json({
          error: {
            message: "El campo 'prompt' es requerido para generar imágenes.",
            code: 400,
            status: "INVALID_ARGUMENT"
          }
        });
      }

      const safeImageConfig: Record<string, any> = {};
      if (config && typeof config === "object") {
        if (typeof config.numberOfImages === "number") {
          safeImageConfig.numberOfImages = Math.min(4, Math.max(1, Math.floor(config.numberOfImages)));
        }
        if (typeof config.outputMimeType === "string") {
          safeImageConfig.outputMimeType = config.outputMimeType;
        }
      }

      const client = getClient(currentApiKey);

      const requestedImageModel = typeof model === "string" && model.trim() ? model.trim() : "imagen-3.0-generate-002";
      const imageModelQueue = [
        requestedImageModel,
        "imagen-3.0-generate-002",
        "imagen-3.0-capability-001"
      ];
      const uniqueImageModelQueue = Array.from(new Set(imageModelQueue));
      let lastError: any = null;
      for (const targetModel of uniqueImageModelQueue) {
        if (res.writableEnded || clientDisconnected) return;
        try {
          const response = await withTimeout(
            client.models.generateImages({
              model: targetModel,
              prompt: prompt.trim().slice(0, 1000),
              config: Object.keys(safeImageConfig).length > 0 ? safeImageConfig : undefined
            }),
            15000,
            targetModel
          );
          if (res.writableEnded || clientDisconnected) return;
          return res.json(response);
        } catch (error: any) {
          lastError = error;
          if (clientDisconnected) return;
        }
      }
      throw lastError || new Error("Todos los modelos de imagen fallaron.");
    } catch (error: any) {
      if (clientDisconnected || res.writableEnded) return;
      const status = toHttpStatus(error?.status || error?.statusCode || error?.error?.code);
      console.error("Error server-side /api/generate-images:", error);
      res.status(status).json({
        error: {
          message: toFriendlyErrorMessage(error, status),
          code: status,
          status: error?.statusText || "INTERNAL_SERVER_ERROR"
        }
      });
    }
  });

  // Vite middleware for development vs static asset serving for production
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running securely on port ${PORT}`);
  });
}

startServer();
