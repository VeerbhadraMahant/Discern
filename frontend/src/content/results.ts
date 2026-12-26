/**
 * Measured accuracy, copied from scripts/eval_road.py runs (docs/road-safety.md section 7).
 * Only real numbers go here. While the list is empty the site says that none are published.
 */
export interface MeasuredResult {
  /** What was measured, in plain words: "Counting vehicles". */
  what: string;
  /** Formatted as it should be read: "0.91". */
  value: string;
  /** What the value means: "precision, share of flags that were right". */
  metric: string;
  /** What it was measured on, with the size: "BDD100K validation, 1,000 images". */
  data: string;
}

export const RESULTS: MeasuredResult[] = [];
