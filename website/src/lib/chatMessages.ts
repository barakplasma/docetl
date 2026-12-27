import type { UIMessage } from "ai";

export const getMessageText = (message: Pick<UIMessage, "parts">): string =>
  message.parts.map((part) => (part.type === "text" ? part.text : "")).join("");
