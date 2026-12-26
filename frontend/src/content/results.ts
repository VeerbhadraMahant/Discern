/**
 * Measured accuracy, from README section 5, where the details are.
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

const CLIPS = "seven real clips, 6.3 minutes, labelled by an AI agent";

export const RESULTS: MeasuredResult[] = [
  { what: "Finding road users, clear day", value: "0.71", metric: "F1 score, where 1 is perfect", data: "100 BDD100K photos; 0.71 in rain and 0.60 at night, 100 photos each" },
  { what: "Bare heads found", value: "0.53", metric: "share of bare heads found; 0.94 of those reported were right", data: "198 held-out pictures, riders 100 pixels tall" },
  { what: "Collisions, by measuring alone", value: "0 of 5", metric: "labelled collisions found. This is why a vision model now looks for crashes too", data: CLIPS },
  { what: "Collisions, with the vision model", value: "1 of 2", metric: "labelled collisions found, with no false one. The other clips have not been scored again yet", data: "two of the seven clips and four 6-second windows" },
  { what: "Near misses", value: "0 of 1", metric: "labelled near misses found; all 4 flags were wrong", data: CLIPS },
  { what: "Person on the road", value: "2 of 7", metric: "labelled moments found; all 13 flags were right, 12 of them at one junction", data: CLIPS },
];
