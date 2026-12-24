interface CheckerPieceProps {
  piece: number; // +1/+2 Black, -1/-2 White
  idSuffix?: string;
}

export default function CheckerPiece({ piece, idSuffix = 'p' }: CheckerPieceProps) {
  if (piece === 0) return null;
  const isBlack = piece > 0;
  const isKing = Math.abs(piece) === 2;
  const gradId = `g-${isBlack ? 'b' : 'w'}-${idSuffix}`;

  return (
    <svg viewBox="0 0 100 100" width="100%" height="100%" aria-hidden="true">
      <defs>
        <radialGradient id={gradId} cx="35%" cy="28%" r="72%">
          {isBlack ? (
            <>
              <stop offset="0%" stopColor="#56504a" />
              <stop offset="52%" stopColor="#26221f" />
              <stop offset="100%" stopColor="#12100e" />
            </>
          ) : (
            <>
              <stop offset="0%" stopColor="#fffdf9" />
              <stop offset="60%" stopColor="#ebe1d2" />
              <stop offset="100%" stopColor="#c5b49b" />
            </>
          )}
        </radialGradient>
      </defs>
      <ellipse cx="50" cy="56" rx="43" ry="39" fill="rgba(0,0,0,0.42)" />
      <circle
        cx="50"
        cy="50"
        r="43"
        fill={`url(#${gradId})`}
        stroke={isBlack ? '#0b0a09' : '#9c8b74'}
        strokeWidth="2.5"
      />
      <circle
        cx="50"
        cy="50"
        r="34"
        fill="none"
        stroke={isBlack ? 'rgba(255,255,255,0.12)' : 'rgba(90,70,45,0.2)'}
        strokeWidth="2"
      />
      <circle
        cx="50"
        cy="50"
        r="24"
        fill="none"
        stroke={isBlack ? 'rgba(255,255,255,0.08)' : 'rgba(90,70,45,0.16)'}
        strokeWidth="1.5"
      />
      {isKing && (
        <path
          d="M27 61 L30 41 L42 50 L50 35 L58 50 L70 41 L73 61 Z M28 65 H72 V70 H28 Z"
          fill="#ecc166"
          stroke="#7d5318"
          strokeWidth="2"
          strokeLinejoin="round"
        />
      )}
    </svg>
  );
}
