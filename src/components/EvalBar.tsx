interface EvalBarProps {
  evalBlack: number; // +1 = Black winning, -1 = White winning
}

export default function EvalBar({ evalBlack }: EvalBarProps) {
  const clamped = Math.max(-1, Math.min(1, evalBlack));
  const whitePct = ((1 - clamped) / 2) * 100;
  const formatted = `${clamped >= 0 ? '+' : ''}${clamped.toFixed(2)}`;

  return (
    <div className="eval-bar" title={`Position evaluation (Black perspective): ${formatted}`}>
      <div className="eval-bar-fill-white" style={{ height: `${whitePct}%` }} />
      <div className="eval-bar-fill-black" />
      <div className="eval-bar-midline" />
      {clamped < 0 && <span className="eval-bar-label top">{formatted}</span>}
      {clamped >= 0 && <span className="eval-bar-label bottom">{formatted}</span>}
    </div>
  );
}
