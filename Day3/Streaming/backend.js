// npm install @anthropic-ai/sdk socket.io

const { Anthropic } = require("@anthropic-ai/sdk");

const client = new Anthropic({
  apiKey: process.env.ANTHROPIC_API_KEY,
});

io.on("connection", (socket) => {
  socket.on("user_message", async (data) => {
    const { message, sessionId } = data;

    const stream = await client.messages.stream({
      model: "claude-3-haiku-20240307",
      max_tokens: 500,
      system: "You are an AI interview coach.",
      messages: [{ role: "user", content: message }],
    });

    // Send tokens as they arrive
    stream.on("text", (text) => {
      socket.emit("token", { text, sessionId });
    });

    // When done
    stream.on("end", () => {
      socket.emit("stream_done", { sessionId });
    });
  });
});