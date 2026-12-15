const DEFAULT_TIMEOUT_MS = 8000;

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

async function checkRenderHealth(
  env,
  { fetchImpl = fetch, timeoutMs = DEFAULT_TIMEOUT_MS, logger = console } = {},
) {
  const url = renderHealthUrl(env.RENDER_ORIGIN);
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
        elapsed_ms: elapsedMs,
      }),
    );
    throw new Error(
      timedOut ? "Render health check timed out." : "Render health request failed.",
    );
  }

  const elapsedMs = Date.now() - startedAt;
  logger.log(
    JSON.stringify({
      event: "render_health_check",
      status: response.status,
      elapsed_ms: elapsedMs,
    }),
  );
  if (response.status < 200 || response.status >= 300) {
    throw new Error(`Render health check returned HTTP ${response.status}.`);
  }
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
