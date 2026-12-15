const DEFAULT_TIMEOUT_MS = 60000;
const DEFAULT_ATTEMPTS = 2;
const DEFAULT_RETRY_DELAY_MS = 10000;
const RETRYABLE_STATUSES = new Set([502, 503, 504]);

function renderHealthUrl(origin) {
  if (typeof origin !== "string" || !origin.trim()) {
    throw new Error("RENDER_ORIGIN must be configured.");
  }

  const parsed = new URL(origin);
  if (
    parsed.protocol !== "https:" ||
    !parsed.hostname.endsWith(".onrender.com") ||
    parsed.username ||
    parsed.password ||
    parsed.pathname !== "/" ||
    parsed.search ||
    parsed.hash
  ) {
    throw new Error("RENDER_ORIGIN must be an HTTPS Render service origin.");
  }
  return new URL("/healthz", parsed);
}

function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function checkRenderHealth(
  env,
  {
    fetchImpl = fetch,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    attempts = DEFAULT_ATTEMPTS,
    retryDelayMs = DEFAULT_RETRY_DELAY_MS,
    logger = console,
  } = {},
) {
  const url = renderHealthUrl(env.RENDER_ORIGIN);
  let lastError;

  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    const startedAt = Date.now();
    const signal = AbortSignal.timeout(timeoutMs);
    let response;

    try {
      response = await fetchImpl(url, {
        method: "GET",
        redirect: "manual",
        cache: "no-store",
        headers: { "Cache-Control": "no-cache, no-store" },
        signal,
        cf: { cacheTtl: 0, cacheEverything: false },
      });
    } catch (error) {
      const elapsedMs = Date.now() - startedAt;
      const timedOut =
        signal.aborted ||
        error?.name === "AbortError" ||
        error?.name === "TimeoutError";
      logger.log(
        JSON.stringify({
          event: "render_health_check",
          status: timedOut ? "timeout" : "error",
          attempt,
          attempts,
          elapsed_ms: elapsedMs,
        }),
      );
      lastError = new Error(
        timedOut ? "Render health check timed out." : "Render health request failed.",
      );
      if (attempt < attempts) {
        await wait(retryDelayMs);
        continue;
      }
      throw lastError;
    }

    const elapsedMs = Date.now() - startedAt;
    logger.log(
      JSON.stringify({
        event: "render_health_check",
        status: response.status,
        attempt,
        attempts,
        elapsed_ms: elapsedMs,
      }),
    );
    if (response.status >= 200 && response.status < 300) {
      return;
    }

    lastError = new Error(`Render health check returned HTTP ${response.status}.`);
    if (attempt < attempts && RETRYABLE_STATUSES.has(response.status)) {
      await wait(retryDelayMs);
      continue;
    }
    throw lastError;
  }

  throw lastError ?? new Error("Render health check failed.");
}

export function createWorker(options = {}) {
  return {
    async scheduled(controller, env, ctx) {
      await checkRenderHealth(env, options);
    },
  };
}

export const scheduled = createWorker().scheduled;
export default { scheduled };