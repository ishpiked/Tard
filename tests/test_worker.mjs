import assert from "node:assert/strict";
import test from "node:test";

import { createWorker } from "../cloudflare/worker.mjs";

const origin = "https://tard-telegram-bot.onrender.com";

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
  assert.equal(typeof logger.entries[0].elapsed_ms, "number");
});

test("scheduled health check fails on HTTP 503", async () => {
  const logger = mockLogger();
  let requests = 0;
  const worker = createWorker({
    logger,
    fetchImpl: async () => {
      requests += 1;
      return new Response("not ready", { status: 503 });
    },
  });

  await assert.rejects(
    worker.scheduled({}, { RENDER_ORIGIN: origin }, {}),
    /HTTP 503/,
  );
  assert.equal(requests, 1);
  assert.equal(logger.entries[0].status, 503);
});

test("scheduled health check fails on timeout", async () => {
  const logger = mockLogger();
  const worker = createWorker({
    logger,
    timeoutMs: 5,
    fetchImpl: (_url, { signal }) =>
      new Promise((resolve, reject) => {
        signal.addEventListener(
          "abort",
          () => reject(signal.reason),
          { once: true },
        );
      }),
  });

  await assert.rejects(
    worker.scheduled({}, { RENDER_ORIGIN: origin }, {}),
    /timed out/,
  );
  assert.equal(logger.entries[0].status, "timeout");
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
