/* Minimal SSE reader over fetch streaming.
 *
 * The run contract (server protocol.py) is one POST → one SSE stream.
 * EventSource can't POST, so we read the ReadableStream ourselves.
 */

export interface SseEvent {
  event: string;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  data: any;
}

export async function* readSse(
  response: Response,
): AsyncGenerator<SseEvent> {
  if (!response.body) {
    throw new Error("SSE response has no body");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });

      // Events are separated by a blank line.
      for (;;) {
        const sep = buffer.indexOf("\n\n");
        if (sep === -1) {
          break;
        }
        const block = buffer.slice(0, sep);
        buffer = buffer.slice(sep + 2);

        let event: string | null = null;
        let data: string | null = null;
        for (const line of block.split("\n")) {
          if (line.startsWith("event: ")) {
            event = line.slice("event: ".length);
          } else if (line.startsWith("data: ")) {
            data = line.slice("data: ".length);
          }
        }
        if (event !== null && data !== null) {
          yield { event, data: JSON.parse(data) };
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}
