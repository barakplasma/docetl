import {
  createUIMessageStreamResponse,
  toUIMessageStream,
  type StreamTextResult,
  type ToolSet,
} from "ai";

export const chatStreamResponse = <TOOLS extends ToolSet>(
  stream: StreamTextResult<TOOLS, never, never>["stream"],
): Response =>
  createUIMessageStreamResponse({
    stream: toUIMessageStream({
      stream,
      // The default hides the reason, such as a wrong personal API key
      onError: (error) =>
        error instanceof Error ? error.message : "An unexpected error occurred",
    }),
  });
