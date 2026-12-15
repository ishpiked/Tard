import assert from "node:assert/strict";
import test from "node:test";

import { createWorker } from "../cloudflare/worker.mjs";

const origin = "https://example.onrender.com";

function mockLogger() {
  const entries = [];
  return {
    entries,
    log(entry) {
      entries.push(JSON.parse(entry));
    },
  };
}

test("scheduled health check makes one uncached manual-redirect GET", async () => {
  let requests = 0;
  const logger = mockLogger();
  const worker = createWorker({
    logger,
    fetchImpl: async (url, options) => {
      requests += 1;
      assert.equal(url.href, `${origin}/healthz`);
      assert.equal(options.method, "GET");
      assert.equal(options.redirect, "manual");
      assert.equal(options.cache, "no-store");
      assert.equal(options.headers["Cache-Control"], "no-cache, no-store");
      return new Response("ok", { status: 200 });
    },
  });

  await worker.scheduled({}, { RENDER_ORIGIN: origin }, {});

  assert.equal(requests, 1);
  assert.equal(logger.entries.length, 1);
  assert.equal(logger.entries[0].status, 200);
  assert.equal(logger.entries[0].attempt, 1);
  assert.equal(typeof logger.entries[0].elapsed_ms, "number");
});

test("scheduled health check retries a cold-start 503 then succeeds", async () => {
  const logger = mockLogger();
  let requests = 0;
  const worker = createWorker({
    logger,
    retryDelayMs: 0,
    fetchImpl: async () => {
      requests += 1;
      if (requests === 1) {
        return new Response("not ready", { status: 503 });
      }
      return new Response("ok", { status: 200 });
    },
  });

  await worker.scheduled({}, { RENDER_ORIGIN: origin }, {});

  assert.equal(requests, 2);
  assert.deepEqual(
    logger.entries.map((entry) => ({ status: entry.status, attempt: entry.attempt })),
    [
      { status: 503, attempt: 1 },
      { status: 200, attempt: 2 },
    ],
  );
});

test("scheduled health check fails on HTTP 503 after retries", async () => {
  const logger = mockLogger();
  let requests = 0;
  const worker = createWorker({
    logger,
    retryDelayMs: 0,
    fetchImpl: async () => {
      requests += 1;
      return new Response("not ready", { status: 503 });
    },
  });

  await assert.rejects(
    worker.scheduled({}, { RENDER_ORIGIN: origin }, {}),
    /HTTP 503/,
  );
  assert.equal(requests, 2);
  assert.deepEqual(
    logger.entries.map((entry) => entry.status),
    [503, 503],
  );
});

test("scheduled health check does not retry a non-retryable HTTP status", async () => {
  const logger = mockLogger();
  let requests = 0;
  const worker = createWorker({
    logger,
    retryDelayMs: 0,
    fetchImpl: async () => {
      requests += 1;
      return new Response("not found", { status: 404 });
    },
  });

  await assert.rejects(
    worker.scheduled({}, { RENDER_ORIGIN: origin }, {}),
    /HTTP 404/,
  );
  assert.equal(requests, 1);
});

test("scheduled health check retries timeout then fails", async () => {
  const logger = mockLogger();
  let requests = 0;
  const worker = createWorker({
    logger,
    timeoutMs: 5,
    retryDelayMs: 0,
    fetchImpl: (_url, { signal }) => {
      requests += 1;
      return new Promise((resolve, reject) => {
        signal.addEventListener("abort", () => reject(signal.reason), { once: true });
      });
    },
  });

  await assert.rejects(
    worker.scheduled({}, { RENDER_ORIGIN: origin }, {}),
    /timed out/,
  );
  assert.equal(requests, 2);
  assert.deepEqual(
    logger.entries.map((entry) => entry.status),
    ["timeout", "timeout"],
  );
});

test("scheduled health check rejects non-Render origins", async () => {
  let requests = 0;
  const worker = createWorker({
    fetchImpl: async () => {
      requests += 1;
      return new Response("unexpected", { status: 200 });
    },
  });

  await assert.rejects(
    worker.scheduled({}, { RENDER_ORIGIN: "https://example.com" }, {}),
    /Render service origin/,
  );
  assert.equal(requests, 0);
});