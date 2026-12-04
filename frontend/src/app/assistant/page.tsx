"use client";

import { useRef, useState } from "react";
import {
  Bot,
  Send,
  Sparkles,
  DollarSign,
  Tag,
  Clock,
  User,
  RotateCcw,
} from "lucide-react";
import { api } from "@/lib/api";
import { ChatResponse, RecommendedItem } from "@/types/api";
import ProductCard from "@/components/ProductCard";
import ExplanationModal from "@/components/ExplanationModal";
import ErrorAlert from "@/components/ErrorAlert";

interface Message {
  id: string;
  sender: "user" | "assistant";
  text?: string;
  chatData?: ChatResponse;
  timestamp: string;
}

const STARTER_PROMPTS = [
  "Recommend wireless headphones under ₹5,000 for travel",
  "Best 4K monitors for programming under $350",
  "Smart fitness smartwatch under $80",
  "Gaming mechanical keyboard and mouse under ₹4,500",
  "Smart home plug or speaker under $40",
];

export default function AssistantPage() {
  const [messages, setMessages] = useState<Message[]>([
    {
      id: "initial",
      sender: "assistant",
      text: "Hello! I am your AI Electronics Shopping Assistant, powered by the canonical multi-stage recommendation engine. I parse budgets (in USD or INR), target categories, and semantic features to retrieve real products from the Amazon catalog. What are you shopping for today?",
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedExplainItem, setSelectedExplainItem] = useState<RecommendedItem | null>(null);
  const msgSeqRef = useRef(0);

  const nextId = (prefix: string) => {
    msgSeqRef.current += 1;
    return `${prefix}-${msgSeqRef.current}`;
  };

  const sendMessage = async (text: string) => {
    if (!text.trim() || loading) return;

    const userMsg: Message = {
      id: nextId("u"),
      sender: "user",
      text: text.trim(),
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    };

    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);
    setError(null);

    try {
      // Call real FastAPI POST /chat endpoint
      const response = await api.chatWithAssistant(text.trim(), 4);

      const botMsg: Message = {
        id: nextId("a"),
        sender: "assistant",
        text: response.response_text,
        chatData: response,
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      };

      setMessages((prev) => [...prev, botMsg]);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Error contacting AI Assistant service.";
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    sendMessage(input);
  };

  const handleResetChat = () => {
    setMessages([
      {
        id: "initial",
        sender: "assistant",
        text: "Chat reset. How can I help you find electronics in the catalog today?",
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      },
    ]);
  };

  return (
    <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-10 space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4 border-b border-slate-800 pb-6">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-blue-500/10 border border-blue-500/20 text-xs font-semibold text-blue-400">
            <Bot className="w-3.5 h-3.5" /> Natural Language Shopping Layer
          </div>
          <h1 className="text-3xl font-extrabold text-white tracking-tight">
            AI Shopping Assistant
          </h1>
          <p className="text-xs text-slate-400">
            Natural language intent parsing with real-time constraint resolution and engine retrieval.
          </p>
        </div>

        <button
          onClick={handleResetChat}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-300 transition-colors border border-slate-700"
        >
          <RotateCcw className="w-3.5 h-3.5" /> Reset Chat
        </button>
      </div>

      {/* Suggested Starter Prompts */}
      <div className="space-y-1.5">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Try Asking The Assistant:
        </span>
        <div className="flex flex-wrap gap-2">
          {STARTER_PROMPTS.map((prompt) => (
            <button
              key={prompt}
              onClick={() => sendMessage(prompt)}
              disabled={loading}
              className="text-xs px-3.5 py-1.5 rounded-xl bg-slate-900 border border-slate-800 hover:border-amber-500/40 text-slate-300 hover:text-white transition-all text-left disabled:opacity-50"
            >
              &ldquo;{prompt}&rdquo;
            </button>
          ))}
        </div>
      </div>

      {/* Messages Thread Container */}
      <div className="space-y-6 min-h-[450px]">
        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex flex-col gap-2 ${
              msg.sender === "user" ? "items-end" : "items-start"
            }`}
          >
            {/* Message Bubble */}
            <div
              className={`max-w-2xl rounded-2xl p-4 text-sm leading-relaxed ${
                msg.sender === "user"
                  ? "bg-amber-500 text-slate-950 font-medium rounded-tr-sm shadow-lg shadow-amber-500/10"
                  : "glass-panel border border-slate-800 text-slate-200 rounded-tl-sm shadow-xl"
              }`}
            >
              <div className="flex items-center justify-between gap-4 mb-1 text-[11px] opacity-75">
                <span className="font-bold flex items-center gap-1">
                  {msg.sender === "user" ? (
                    <>
                      <User className="w-3 h-3" /> You
                    </>
                  ) : (
                    <>
                      <Bot className="w-3 h-3 text-amber-400" /> AI Assistant
                    </>
                  )}
                </span>
                <span>{msg.timestamp}</span>
              </div>
              <p className="whitespace-pre-line">{msg.text}</p>

              {/* Parsed Intent Diagnostics Box if response from assistant */}
              {msg.chatData && (
                <div className="mt-3 pt-3 border-t border-slate-700/60 space-y-2 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    {msg.chatData.parsed_intent.display_budget && (
                      <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 flex items-center gap-1 font-semibold">
                        <DollarSign className="w-3 h-3" /> Budget: {msg.chatData.parsed_intent.display_budget}
                      </span>
                    )}

                    {msg.chatData.parsed_intent.matched_categories.length > 0 && (
                      <span className="px-2 py-0.5 rounded bg-blue-500/20 text-blue-300 border border-blue-500/30 flex items-center gap-1">
                        <Tag className="w-3 h-3" /> Category: {msg.chatData.parsed_intent.matched_categories.join(", ")}
                      </span>
                    )}

                    <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-400 flex items-center gap-1">
                      <Clock className="w-3 h-3 text-amber-400" /> Inference: {msg.chatData.latency_ms} ms
                    </span>
                  </div>
                </div>
              )}
            </div>

            {/* Rendered Product Recommendations Carousel/Grid for Assistant Message */}
            {msg.chatData && msg.chatData.items && msg.chatData.items.length > 0 && (
              <div className="w-full mt-2 space-y-2">
                <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-amber-400" />
                  Recommended Products Retrieved from Real Catalog:
                </span>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                  {msg.chatData.items.map((item) => (
                    <ProductCard
                      key={item.item_idx}
                      product={item}
                      onExplain={(it) => setSelectedExplainItem(it)}
                    />
                  ))}
                </div>
              </div>
            )}
          </div>
        ))}

        {/* Loading / Thinking State */}
        {loading && (
          <div className="flex items-center gap-3 p-4 rounded-2xl glass-panel border border-slate-800 max-w-md">
            <div className="w-6 h-6 rounded-full border-2 border-amber-400 border-t-transparent animate-spin" />
            <div className="space-y-0.5">
              <p className="text-xs font-semibold text-white">AI Assistant is reasoning...</p>
              <p className="text-[11px] text-slate-400">
                Parsing budget, retrieving candidates, and evaluating semantic embeddings.
              </p>
            </div>
          </div>
        )}

        {error && <ErrorAlert message={error} onRetry={() => sendMessage(input)} />}
      </div>

      {/* Input Form Bar (Sticky or bottom-placed) */}
      <div className="sticky bottom-4 pt-2">
        <form
          onSubmit={handleSubmit}
          className="p-2 rounded-2xl glass-panel border border-slate-700/80 shadow-2xl flex items-center gap-2"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={loading}
            placeholder="Type your request (e.g. 'Recommend wireless headphones under ₹5,000 for travel')..."
            className="flex-1 px-4 py-3 rounded-xl bg-slate-900 border border-slate-800 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-amber-400"
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="p-3 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold transition-all shadow-lg shadow-amber-500/20 disabled:opacity-40 disabled:hover:bg-amber-500"
            aria-label="Send message"
          >
            <Send className="w-5 h-5" />
          </button>
        </form>
      </div>

      {/* Explanation Modal */}
      <ExplanationModal
        item={selectedExplainItem}
        onClose={() => setSelectedExplainItem(null)}
      />
    </div>
  );
}
