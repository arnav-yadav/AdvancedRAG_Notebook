/** @type {import('next').NextConfig} */
const nextConfig = {
  experimental: {
    // pdf-parse and @xenova/transformers ship native/optional deps that should
    // run on the server, not be bundled into the client or edge runtime.
    serverComponentsExternalPackages: [
      "pdf-parse",
      "@xenova/transformers",
      "@qdrant/js-client-rest",
    ],
  },
  webpack: (config) => {
    // transformers.js pulls in `sharp`/`onnxruntime-node` style optionals that
    // are not needed for our ONNX cross-encoder; ignore the unresolved ones.
    config.resolve.alias = {
      ...config.resolve.alias,
      sharp$: false,
      "onnxruntime-node$": false,
    };
    return config;
  },
};

export default nextConfig;
