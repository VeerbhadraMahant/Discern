/**
 * The clock shared by the video, the overlay and the road timeline. It lives outside React so that
 * playing and scrubbing never re-render the page.
 *
 * `time` is where the playhead is (it follows the pointer at once while scrubbing); `frame` is the
 * time of the picture on screen, which is what the boxes must match.
 */
export class Playback {
  time = 0;
  frame = 0;
  playing = false;
  readonly duration: number;
  private video: HTMLVideoElement | null = null;
  private wanted: number | null = null;
  private stopAt: number | null = null;
  private readonly listeners = new Set<() => void>();

  constructor(duration: number) {
    this.duration = duration;
  }

  subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  private emit() {
    for (const fn of this.listeners) fn();
  }

  attach = (video: HTMLVideoElement): (() => void) => {
    this.video = video;
    this.playing = !video.paused;
    let handle = 0;
    const perFrame = typeof video.requestVideoFrameCallback === "function"; // missing in older Firefox
    const onFrame = (_: number, meta?: { mediaTime: number }) => {
      this.shown(meta?.mediaTime ?? video.currentTime);
      if (perFrame) handle = video.requestVideoFrameCallback(onFrame);
      else if (!video.paused) handle = requestAnimationFrame(onFrame);
    };
    const onPlay = () => {
      this.playing = true;
      if (!perFrame) handle = requestAnimationFrame(onFrame);
      this.emit();
    };
    const onPause = () => {
      this.playing = false;
      this.emit();
    };
    const onSeeked = () => {
      // While the pointer moves, only the latest wanted time is worth another seek.
      if (this.wanted !== null && Math.abs(this.wanted - video.currentTime) > 0.01) video.currentTime = this.wanted;
      else {
        this.wanted = null;
        this.shown(video.currentTime); // after quick seeks the last frame may come without a callback
      }
    };
    video.addEventListener("play", onPlay);
    video.addEventListener("pause", onPause);
    video.addEventListener("seeked", onSeeked);
    if (perFrame) handle = video.requestVideoFrameCallback(onFrame);
    return () => {
      video.removeEventListener("play", onPlay);
      video.removeEventListener("pause", onPause);
      video.removeEventListener("seeked", onSeeked);
      if (perFrame) video.cancelVideoFrameCallback(handle);
      else cancelAnimationFrame(handle);
      this.video = null;
      this.playing = false;
    };
  };

  private shown(t: number) {
    this.frame = t;
    // A paused seek lands on the frame just before the wanted time; keep showing the wanted one.
    if (this.wanted === null && (this.playing || Math.abs(t - this.time) > 0.1)) this.time = t;
    if (this.stopAt !== null && t >= this.stopAt) {
      this.stopAt = null;
      this.video?.pause();
    }
    this.emit();
  }

  seek = (t: number) => {
    this.stopAt = null;
    this.jump(t);
  };

  private jump(t: number) {
    this.time = Math.min(this.duration, Math.max(0, t));
    this.wanted = this.time;
    if (this.video && !this.video.seeking) this.video.currentTime = this.time;
    this.emit();
  }

  toggle = () => {
    this.stopAt = null;
    if (this.video?.paused) void this.video.play().catch(() => undefined);
    else this.video?.pause();
  };

  pause = () => this.video?.pause();

  /** Play one moment and stop at its end. */
  playRange = (start: number, end: number) => {
    this.jump(start);
    this.stopAt = Math.min(end, this.duration - 0.05);
    void this.video?.play().catch(() => undefined);
  };
}
