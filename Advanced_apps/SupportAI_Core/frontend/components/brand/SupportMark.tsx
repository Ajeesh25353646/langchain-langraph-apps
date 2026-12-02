interface SupportMarkProps {
  size?: number;
  className?: string;
}

export function SupportMark({ size = 39, className }: SupportMarkProps) {
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 42 42"
      role="img"
      aria-label="SupportOS logo"
    >
      <rect width="42" height="42" rx="12" fill="currentColor" />
      <path
        d="M12 12h10.5a5.5 5.5 0 0 1 0 11H18a5 5 0 0 0 0 10h12"
        fill="none"
        stroke="white"
        strokeWidth="3"
        strokeLinecap="round"
      />
      <circle cx="12" cy="12" r="3" fill="var(--amber)" />
      <circle cx="30" cy="33" r="3" fill="var(--mint)" />
    </svg>
  );
}
