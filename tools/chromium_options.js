/* Sandbox stays enabled. Exceptional CI flags are explicit, separate opt-ins. */
function chromiumOptions(executablePath, args = [], env = process.env) {
  const noSandbox = env.ENDOTRAINER_CHROMIUM_NO_SANDBOX === "1";
  return { executablePath, chromiumSandbox: !noSandbox, args: [
    ...args,
    ...(noSandbox ? ["--no-sandbox"] : []),
    ...(env.ENDOTRAINER_ALLOW_UNSAFE_SWIFTSHADER === "1" ? ["--enable-unsafe-swiftshader"] : []),
  ] };
}
module.exports = { chromiumOptions };
