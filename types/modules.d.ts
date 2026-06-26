// pdf-parse's main entry runs a debug harness that reads a sample PDF at import
// time, so we import the implementation directly. That deep path ships no
// types — declare it here, reusing the shape of the package's own typings.
declare module "pdf-parse/lib/pdf-parse.js" {
  import pdfParse from "pdf-parse";
  export default pdfParse;
}
