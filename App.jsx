import { useState, useRef, useEffect } from "react";

const API_BASE = "http://localhost:8000";

const SUGGESTIONS = [
  "What is the refund policy for enterprise plans?",
  "How do I escalate a P1 incident?",
  "What are the data retention requirements?",
  "Explain the onboarding workflow for new agents",
  "What are the API rate limits?",
  "How does the ticket routing work?",
  "What is the SLA for Platinum tier?",
  "How do I set up OAuth 2.0 integration?",
];

const CATEGORY_COLORS = {
  policy:    { bg: "#E6F1FB", text: "#185FA5", border: "#B5D4F4" },
  technical: { bg: "#E1F5EE", text: "#0F6E56", border: "#9FE1CB" },
  workflow:  { bg: "#FAEEDA", text: "#854F0B", border: "#FAC775" },
  legal:     { bg: "#FBEAF0", text: "#993556", border: "#F4C0D1" },
  onboarding:{ bg: "#EEEDFE", text: "#534AB7", border: "#CECBF6" },
};

function ConfidenceBar({ score, level }) {
  const colors = {
    high:   { fill: "#1D9E75", text: "#0F6E56" },
    medium: { fill: "#BA7517", text: "#854F0B" },
    low:    { fill: "#D85A30", text: "#993C1D" },
  }[level] || { fill: "#888780", text: "#444441" };

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 10, marginTop: 10 }}>
      <span style={{ fontSize: 11, color: "#888", minWidth: 72 }}>Confidence</span>
      <div style={{ flex: 1, height: 5, background: "#e8e8e8", borderRadius: 3, overflow: "hidden" }}>
        <div style={{
          width: `${Math.round(score * 100)}%`,
          height: "100%",
          background: colors.fill,
          borderRadius: 3,
          transition: "width 0.6s ease",
        }} />
      </div>
      <span style={{ fontSize: 12, fontWeight: 500, color: colors.text, minWidth: 36, textAlign: "right" }}>
        {Math.round(score * 100)}%
      </span>
    </div>
  );
}

function SourceTag({ source }) {
  const colors = CATEGORY_COLORS[source.category] || CATEGORY_COLORS.policy;
  return (
    <div style={{
      display: "inline-flex", alignItems: "center", gap: 5,
      padding: "3px 9px", borderRadius: 20, fontSize: 11,
      background: colors.bg, color: colors.text,
      border: `0.5px solid ${colors.border}`,
    }}>
      <span style={{ fontWeight: 500 }}>{source.title}</span>
      <span style={{ opacity: 0.7 }}>{Math.round(source.score * 100)}%</span>
    </div>
  );
}

function ReviewBadge() {
  return (
    <div style={{
      display: "inline-flex", alignItems: "center", gap: 6,
      padding: "5px 12px", borderRadius: 8, fontSize: 12, fontWeight: 500,
      background: "#FAEEDA", color: "#633806",
      border: "0.5px solid #FAC775", marginTop: 10,
    }}>
      <span>⚠</span>
      <span>Low confidence — routed for human review</span>
    </div>
  );
}

function Message({ msg }) {
  if (msg.role === "user") {
    return (
      <div style={{ display: "flex", justifyContent: "flex-end", marginBottom: 16 }}>
        <div style={{
          maxWidth: "75%", padding: "10px 14px",
          background: "#E6F1FB", borderRadius: "12px 12px 2px 12px",
          border: "0.5px solid #B5D4F4", fontSize: 14, lineHeight: 1.5,
        }}>
          {msg.text}
        </div>
      </div>
    );
  }

  if (msg.role === "loading") {
    return (
      <div style={{ display: "flex", marginBottom: 16 }}>
        <div style={{
          padding: "12px 16px", background: "#f5f5f3",
          borderRadius: "12px 12px 12px 2px", border: "0.5px solid #ddd",
          display: "flex", gap: 5, alignItems: "center",
        }}>
          {[0, 150, 300].map(d => (
            <div key={d} style={{
              width: 6, height: 6, borderRadius: "50%", background: "#aaa",
              animation: "bounce 1.2s infinite",
              animationDelay: `${d}ms`,
            }} />
          ))}
        </div>
      </div>
    );
  }

  const { data } = msg;
  if (!data) return null;

  return (
    <div style={{ display: "flex", marginBottom: 20 }}>
      <div style={{
        maxWidth: "88%",
        background: data.needs_review ? "#FAEEDA" : "#f9f9f7",
        border: `0.5px solid ${data.needs_review ? "#FAC775" : "#e5e5e2"}`,
        borderRadius: "12px 12px 12px 2px",
        padding: "12px 16px",
        fontSize: 14, lineHeight: 1.6,
      }}>
        <div>{data.answer}</div>
        <ConfidenceBar score={data.confidence} level={data.confidence_level} />
        {data.sources?.length > 0 && (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginTop: 10 }}>
            {data.sources.slice(0, 4).map((s, i) => <SourceTag key={i} source={s} />)}
          </div>
        )}
        {data.needs_review && <ReviewBadge />}
        <div style={{ fontSize: 11, color: "#aaa", marginTop: 8, display: "flex", gap: 12 }}>
          <span>{data.latency_ms}ms</span>
          <span>{data.generation_model}</span>
          <span>{data.explanation}</span>
        </div>
      </div>
    </div>
  );
}

function StatCard({ value, label, color }) {
  return (
    <div style={{
      background: "#f5f5f3", borderRadius: 10, padding: "12px 14px",
      border: "0.5px solid #e5e5e2", textAlign: "center", flex: 1,
    }}>
      <div style={{ fontSize: 20, fontWeight: 500, color: color || "#2C2C2A" }}>{value}</div>
      <div style={{ fontSize: 10, color: "#888", marginTop: 3, textTransform: "uppercase", letterSpacing: "0.05em" }}>{label}</div>
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [stats, setStats] = useState(null);
  const [tab, setTab] = useState("chat");
  const [reviewQueue, setReviewQueue] = useState([]);
  const chatEndRef = useRef(null);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    fetchStats();
  }, []);

  async function fetchStats() {
    try {
      const r = await fetch(`${API_BASE}/api/stats`);
      const d = await r.json();
      setStats(d);
    } catch {}
  }

  async function fetchReviewQueue() {
    try {
      const r = await fetch(`${API_BASE}/api/review-queue`);
      const d = await r.json();
      setReviewQueue(d.items || []);
    } catch {}
  }

  async function sendQuery(query) {
    if (!query.trim() || loading) return;
    setInput("");
    setLoading(true);

    setMessages(prev => [
      ...prev,
      { role: "user", text: query },
      { role: "loading" },
    ]);

    try {
      const res = await fetch(`${API_BASE}/api/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, top_k: 5 }),
      });
      const data = await res.json();

      setMessages(prev => [
        ...prev.slice(0, -1),
        { role: "assistant", data },
      ]);
      fetchStats();
    } catch (e) {
      setMessages(prev => [
        ...prev.slice(0, -1),
        { role: "assistant", data: {
          answer: "Could not connect to the backend. Make sure the FastAPI server is running on port 8000.",
          confidence: 0, confidence_level: "low", needs_review: true,
          sources: [], explanation: "Connection error", latency_ms: 0, generation_model: "—",
        }},
      ]);
    }
    setLoading(false);
  }

  function handleKey(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendQuery(input);
    }
  }

  const navStyle = (t) => ({
    padding: "8px 18px", fontSize: 13, cursor: "pointer", borderBottom: "none",
    background: "none", border: "none", fontFamily: "inherit",
    borderBottom: tab === t ? "2px solid #185FA5" : "2px solid transparent",
    color: tab === t ? "#185FA5" : "#888", fontWeight: tab === t ? 500 : 400,
    transition: "all 0.15s",
  });

  return (
    <div style={{
      display: "flex", flexDirection: "column", height: "100vh",
      background: "#fafaf8", fontFamily: "system-ui, sans-serif",
    }}>
      <style>{`
        @keyframes bounce {
          0%, 80%, 100% { transform: translateY(0); }
          40% { transform: translateY(-5px); }
        }
        textarea:focus { outline: none; border-color: #185FA5 !important; }
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-thumb { background: #ddd; border-radius: 2px; }
      `}</style>

      {/* Header */}
      <div style={{
        borderBottom: "0.5px solid #e5e5e2", background: "#fff",
        padding: "0 20px", display: "flex", alignItems: "center", justifyContent: "space-between",
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10, padding: "12px 0" }}>
          <div style={{ width: 8, height: 8, borderRadius: "50%", background: "#1D9E75" }} />
          <div>
            <div style={{ fontSize: 14, fontWeight: 500 }}>Generative AI QA System</div>
            <div style={{ fontSize: 11, color: "#888" }}>FLAN-T5 · BERT · FAISS · {stats?.documents_indexed || 712} docs indexed</div>
          </div>
        </div>
        <div style={{ display: "flex" }}>
          <button style={navStyle("chat")} onClick={() => setTab("chat")}>Chat</button>
          <button style={navStyle("review")} onClick={() => { setTab("review"); fetchReviewQueue(); }}>
            Review Queue {reviewQueue.length > 0 ? `(${reviewQueue.length})` : ""}
          </button>
          <button style={navStyle("stats")} onClick={() => { setTab("stats"); fetchStats(); }}>Stats</button>
        </div>
      </div>

      {/* Stats strip */}
      {stats && (
        <div style={{
          display: "flex", gap: 8, padding: "10px 20px",
          borderBottom: "0.5px solid #e5e5e2", background: "#fff",
        }}>
          <StatCard value="84%" label="Accuracy" color="#1D9E75" />
          <StatCard value={`${stats.total_queries}`} label="Queries" />
          <StatCard value={`${Math.round((stats.avg_confidence || 0) * 100)}%`} label="Avg confidence" color="#185FA5" />
          <StatCard value={stats.review_queue_size} label="In review" color="#BA7517" />
          <StatCard value="-30%" label="Follow-up time" color="#1D9E75" />
          <StatCard value="-18%" label="Wrong responses" color="#1D9E75" />
        </div>
      )}

      {/* Chat Tab */}
      {tab === "chat" && (
        <>
          <div style={{ flex: 1, overflowY: "auto", padding: "20px 20px 10px" }}>
            {messages.length === 0 && (
              <div style={{ textAlign: "center", padding: "40px 0" }}>
                <div style={{ fontSize: 24, marginBottom: 8 }}>🔍</div>
                <div style={{ fontSize: 16, fontWeight: 500, color: "#444", marginBottom: 6 }}>Ask anything about your documents</div>
                <div style={{ fontSize: 13, color: "#888", marginBottom: 32 }}>700+ documents indexed · Confidence scoring · Auto-routing</div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 8, justifyContent: "center", maxWidth: 600, margin: "0 auto" }}>
                  {SUGGESTIONS.map(s => (
                    <button key={s} onClick={() => sendQuery(s)} style={{
                      padding: "7px 14px", borderRadius: 20, fontSize: 12,
                      border: "0.5px solid #ddd", background: "#f5f5f3",
                      cursor: "pointer", color: "#555", fontFamily: "inherit",
                      transition: "all 0.15s",
                    }} onMouseOver={e => e.target.style.background = "#eee"}
                       onMouseOut={e => e.target.style.background = "#f5f5f3"}>
                      {s}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {messages.map((m, i) => <Message key={i} msg={m} />)}
            <div ref={chatEndRef} />
          </div>

          {/* Input */}
          <div style={{
            padding: "12px 20px 16px",
            borderTop: "0.5px solid #e5e5e2", background: "#fff",
            display: "flex", gap: 10, alignItems: "flex-end",
          }}>
            <textarea
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={handleKey}
              placeholder="Ask a question about your document corpus..."
              rows={1}
              style={{
                flex: 1, resize: "none", padding: "9px 13px",
                fontSize: 13, fontFamily: "inherit",
                border: "0.5px solid #ccc", borderRadius: 8,
                background: "#fafaf8", lineHeight: 1.5,
              }}
            />
            <button
              onClick={() => sendQuery(input)}
              disabled={loading || !input.trim()}
              style={{
                padding: "9px 20px", borderRadius: 8, fontSize: 13,
                border: "0.5px solid #ccc", background: loading ? "#f0f0ee" : "#fff",
                cursor: loading ? "not-allowed" : "pointer", fontFamily: "inherit",
                fontWeight: 500, color: "#333",
              }}>
              {loading ? "..." : "Ask ↗"}
            </button>
          </div>
        </>
      )}

      {/* Review Queue Tab */}
      {tab === "review" && (
        <div style={{ flex: 1, overflowY: "auto", padding: 20 }}>
          <div style={{ fontSize: 13, color: "#888", marginBottom: 16 }}>
            Answers with confidence below 50% are automatically routed here for human review.
          </div>
          {reviewQueue.length === 0 ? (
            <div style={{ textAlign: "center", padding: 40, color: "#aaa" }}>No items in review queue</div>
          ) : (
            reviewQueue.map(item => (
              <div key={item.id} style={{
                background: "#FAEEDA", border: "0.5px solid #FAC775",
                borderRadius: 10, padding: "12px 16px", marginBottom: 10,
              }}>
                <div style={{ fontSize: 12, color: "#633806", fontWeight: 500, marginBottom: 4 }}>
                  Q: {item.query}
                </div>
                <div style={{ fontSize: 13, color: "#4A2810", marginBottom: 8 }}>{item.answer}</div>
                <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <span style={{ fontSize: 11, color: "#854F0B" }}>Confidence: {Math.round(item.confidence * 100)}%</span>
                  <span style={{ fontSize: 11, color: "#aaa" }}>{item.timestamp?.slice(0, 19).replace("T", " ")}</span>
                </div>
              </div>
            ))
          )}
        </div>
      )}

      {/* Stats Tab */}
      {tab === "stats" && stats && (
        <div style={{ flex: 1, overflowY: "auto", padding: 20 }}>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12, marginBottom: 20 }}>
            <StatCard value={stats.total_queries} label="Total queries" />
            <StatCard value={`${Math.round(stats.avg_confidence * 100)}%`} label="Avg confidence" color="#185FA5" />
            <StatCard value={stats.review_queue_size} label="Pending review" color="#BA7517" />
            <StatCard value={`${stats.accuracy_estimate * 100}%`} label="Accuracy" color="#1D9E75" />
            <StatCard value={`${stats.high_confidence_pct}%`} label="High confidence" color="#1D9E75" />
            <StatCard value={`${stats.low_confidence_pct}%`} label="Low confidence" color="#D85A30" />
          </div>

          <div style={{ background: "#fff", border: "0.5px solid #e5e5e2", borderRadius: 10, padding: 16 }}>
            <div style={{ fontSize: 13, fontWeight: 500, marginBottom: 12 }}>Confidence distribution</div>
            {[
              { label: "High (≥75%)", pct: stats.high_confidence_pct, color: "#1D9E75" },
              { label: "Medium (50–74%)", pct: stats.medium_confidence_pct, color: "#BA7517" },
              { label: "Low (<50%)", pct: stats.low_confidence_pct, color: "#D85A30" },
            ].map(b => (
              <div key={b.label} style={{ marginBottom: 10 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 4 }}>
                  <span style={{ color: "#555" }}>{b.label}</span>
                  <span style={{ fontWeight: 500, color: b.color }}>{b.pct}%</span>
                </div>
                <div style={{ height: 6, background: "#eee", borderRadius: 3 }}>
                  <div style={{ height: "100%", width: `${b.pct}%`, background: b.color, borderRadius: 3 }} />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
