import { useEffect, useState } from "react";

function Chat({ socket }) {
  const [response, setResponse] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);

  useEffect(() => {
    socket.on("token", ({ text }) => {
      setResponse((prev) => prev + text);
    });

    socket.on("stream_done", () => {
      setIsStreaming(false);
    });

    return () => {
      socket.off("token");
      socket.off("stream_done");
    };
  }, [socket]);

  return (
    <div>
      <div>
        {response}
        {isStreaming && <span className="cursor">|</span>}
      </div>
    </div>
  );
}

export default Chat;