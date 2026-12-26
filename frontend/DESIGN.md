# Discern site design

The site is a traffic engineer's incident sheet: white paper, road signs, and one strip of road that is the
clip. It must make a reviewer look at the right second, and never sound more certain than the analyser.

## Colour

Tokens live in `src/index.css`; `src/lib/tokens.test.ts` checks the contrast of every pair that carries text.

| Token | Use |
|-|-|
| `sheet`, `verge` | Page, and the ground beside the road |
| `ink`, `muted`, `line`, `rule` | Text, secondary text, control borders, dividers |
| `road`, `paint` | Timeline, player surround, footer |
| `blue`, `blue-dark`, `blue-tint` | The sign panel, actions, links, focus, selection |
| `likely` (red), `review` (amber) | **Only** the two certainties of an event. Never an error, warning or ornament |

Certainty is never colour alone: a likely event is a square red plate, one to review is a round amber plate,
and the word is always written next to it. Light theme only.

## Type

IBM Plex Sans in its condensed bold cut (`.sign`) is the sign lettering for headings and buttons; the normal cut is
for reading. IBM Plex Mono (`.code`) is for timecodes and nothing else. Sentence case throughout.

## Shape and layout

- One blue sign panel (`.panel`, inset white border) per page. It holds the one thing the page says.
- Sections are ruled lists, not cards. No nested boxes, shadows, gradients or blur.
- Player and events sit side by side from 1024 px, stacked below. The picture always reserves its space.

## The road

`RoadTimeline` is the signature. Its lane dashes are the time scale (the caption says what one dash is worth), the
painted stretches are events, the signs stand at their peak and the car is the playhead. Signs that would
overlap share a post and show a count. It is a slider for the keyboard: arrows 0.1 s, Shift+arrow 1 s, Page
Up and Down 5 s, Home and End. The signs are one tab stop with arrow keys between them.

## Pictograms

The seven checks have their own SVG pictograms in `Pictogram.tsx`, drawn for 24 px. A check that did not run is
drawn as a dashed outline. Everything else uses Phosphor icons.

## Motion

Only the car moves on its own. Signs are planted once when a report opens, off under reduced motion.

## Words

- A finding is a "moment" that was "flagged", never an accident or an offence.
- A skipped check says "Not checked" and why. No findings is "Nothing flagged by the N checks that ran", never "safe".
- Every number on the page comes from the report, or from `src/content/results.ts` with its data named.
- An error says what happened and what to do next.
