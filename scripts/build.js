"use strict";

const fs = require("node:fs");
const path = require("node:path");

const root = path.resolve(__dirname, "..");
const output = path.join(root, "dist");
fs.rmSync(output, { recursive: true, force: true });
fs.cpSync(path.join(root, "public"), output, { recursive: true });
fs.copyFileSync(path.join(root, "sample_queue.csv"), path.join(output, "sample_queue.csv"));

const apiBaseUrl = (process.env.API_BASE_URL || "").trim().replace(/\/+$/, "");
const config = `window.APP_CONFIG = ${JSON.stringify({ apiBaseUrl })};\n`;
fs.writeFileSync(path.join(output, "config.js"), config, "utf8");
