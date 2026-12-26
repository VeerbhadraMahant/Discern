import { useId, useState } from "react";

/** The same frame before and after cleaning, split at a position the visitor moves. */
export function BeforeAfter({ beforeUrl, afterUrl, label }: { beforeUrl: string; afterUrl: string; label: string }) {
  const id = useId();
  const [pos, setPos] = useState(50);
  return (
    <div>
      <div className="relative overflow-hidden bg-road">
        <img src={afterUrl} alt={`${label}, after cleaning`} loading="lazy" className="block w-full" />
        <img
          src={beforeUrl}
          alt={`${label}, before cleaning`}
          loading="lazy"
          className="absolute inset-0 size-full object-cover"
          style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}
        />
        <span className="pointer-events-none absolute inset-y-0 w-0.5 bg-sheet" style={{ left: `${pos}%` }} aria-hidden="true" />
      </div>
      <label htmlFor={id} className="mt-2 flex justify-between text-sm" aria-hidden="true">
        <span>Before</span>
        <span>After</span>
      </label>
      <input
        id={id}
        type="range"
        value={pos}
        onChange={(e) => setPos(Number(e.target.value))}
        aria-label={`${label}: how much of the picture before cleaning is shown`}
        aria-valuetext={`${pos} percent before, ${100 - pos} percent after`}
        className="h-11 w-full"
      />
    </div>
  );
}
