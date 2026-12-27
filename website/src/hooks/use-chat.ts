import { useMemo, useState } from "react";
import { Chat, useChat as useAiChat } from "@ai-sdk/react";
import {
  DefaultChatTransport,
  generateId,
  getToolName,
  isToolUIPart,
  type UIMessage,
} from "ai";
import { getMessageText } from "@/lib/chatMessages";

export interface ToolInvocation {
  toolCallId: string;
  toolName: string;
  state: "partial-call" | "call" | "result";
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  args?: any;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  result?: any;
}

export interface ChatMessage {
  id: string;
  role: UIMessage["role"];
  content: string;
  toolInvocations?: ToolInvocation[];
}

interface UseChatOptions {
  api: string;
  /** Chats with the same id share messages, also after their component unmounts. */
  id?: string;
  headers?: Record<string, string>;
  body?: Record<string, unknown>;
  onFinish?: () => void;
  onError?: (error: Error) => void;
}

interface ChatEntry {
  chat: Chat<UIMessage>;
  options: UseChatOptions;
}

const sharedChats = new Map<string, ChatEntry>();

function createEntry(options: UseChatOptions): ChatEntry {
  // The chat outlives a render, so it reads the latest options through `entry`.
  const entry = { options } as ChatEntry;
  entry.chat = new Chat<UIMessage>({
    id: options.id,
    transport: new DefaultChatTransport({
      api: options.api,
      headers: () => entry.options.headers ?? {},
      body: () => entry.options.body ?? {},
    }),
    onFinish: ({ isAbort, isError }) => {
      if (!isAbort && !isError) entry.options.onFinish?.();
    },
    onError: (error) => entry.options.onError?.(error),
  });
  if (options.id) sharedChats.set(options.id, entry);
  return entry;
}

function toToolInvocations(parts: UIMessage["parts"]): ToolInvocation[] {
  return parts.filter(isToolUIPart).map((part) => ({
    toolCallId: part.toolCallId,
    toolName: getToolName(part),
    state:
      part.state === "output-available" || part.state === "output-error"
        ? "result"
        : part.state === "input-streaming"
          ? "partial-call"
          : "call",
    args: part.input,
    result:
      part.state === "output-error" ? { error: part.errorText } : part.output,
  }));
}

/** One message per model step, so tool calls stay next to the text they follow. */
export function toChatMessages(message: UIMessage): ChatMessage[] {
  const steps: UIMessage["parts"][] = [[]];
  for (const part of message.parts) {
    if (part.type !== "step-start") steps[steps.length - 1].push(part);
    else if (steps[steps.length - 1].length > 0) steps.push([]);
  }
  return steps.map((parts, i) => {
    const toolInvocations = toToolInvocations(parts);
    return {
      id: i === 0 ? message.id : `${message.id}-${i}`,
      role: message.role,
      content: getMessageText({ parts }),
      ...(toolInvocations.length > 0 && { toolInvocations }),
    };
  });
}

const toUIMessage = ({
  id = generateId(),
  role,
  content,
}: Omit<ChatMessage, "id"> & { id?: string }): UIMessage => ({
  id,
  role,
  parts: [{ type: "text", text: content }],
});

export function useChat(options: UseChatOptions) {
  const [entry] = useState(
    () => (options.id && sharedChats.get(options.id)) || createEntry(options),
  );
  entry.options = options;

  const { messages, setMessages, sendMessage, status, stop, error } = useAiChat(
    { chat: entry.chat },
  );
  const [input, setInput] = useState("");

  return {
    messages: useMemo(() => messages.flatMap(toChatMessages), [messages]),
    /** Keeps text only: tool calls of the given messages are dropped. */
    setMessages: (next: ChatMessage[]) => setMessages(next.map(toUIMessage)),
    /** `body` adds to the hook's body, for state set in the same event. */
    append: (
      message: { id?: string; role: "user"; content: string },
      body?: Record<string, unknown>,
    ) => sendMessage(toUIMessage(message), { body }),
    input,
    handleInputChange: (e: { target: { value: string } }) =>
      setInput(e.target.value),
    handleSubmit: (e?: { preventDefault?: () => void }) => {
      e?.preventDefault?.();
      if (!input) return;
      sendMessage(toUIMessage({ role: "user", content: input }));
      setInput("");
    },
    isLoading: status === "submitted" || status === "streaming",
    stop,
    error,
  };
}
