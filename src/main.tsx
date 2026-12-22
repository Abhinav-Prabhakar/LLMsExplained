import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource/atkinson-hyperlegible/latin-400.css";
import "@fontsource/atkinson-hyperlegible/latin-700.css";
import "@fontsource/patrick-hand/latin-400.css";
import "@fontsource/caveat/latin-600.css";
import "./index.css";
import "./home/home.css";
import "./gpt2/kit/kit.css";
import "./gpt2/course.css";
import "./books/book.css";
import "./home/build.css";
import "./components/library.css";
import App from "./App";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
