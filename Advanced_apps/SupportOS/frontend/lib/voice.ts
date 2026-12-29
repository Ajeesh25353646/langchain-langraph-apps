/**
 * Browser WebRTC client for the SupportOS voice service (SmallWebRTC).
 *
 * Flow: POST /api/offer with SDP offer + request_data.ticketId -> answer ->
 * remote audio plays; trickle ICE candidates go to PATCH /api/offer.
 */

export const VOICE_API_URL = (
  process.env.NEXT_PUBLIC_VOICE_API_URL ?? "http://localhost:8100"
).replace(/\/+$/, "");

export type VoiceState = "idle" | "connecting" | "live" | "ended" | "error";

interface VoiceCallOptions {
  ticketId: string;
  onStateChange?: (state: VoiceState, detail?: string) => void;
}

interface OfferAnswer {
  sdp: string;
  type: RTCSdpType;
  pc_id: string;
}

async function readErrorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown; error?: { message?: string } };
    if (typeof body.detail === "string") {
      return body.detail;
    }
    if (typeof body.error?.message === "string") {
      return body.error.message;
    }
  } catch {
    // Non-JSON error body; fall through to the status line.
  }
  return `Voice service returned status ${response.status}.`;
}

export class VoiceCall {
  private readonly ticketId: string;
  private readonly onStateChange?: (state: VoiceState, detail?: string) => void;
  private pc: RTCPeerConnection | null = null;
  private stream: MediaStream | null = null;
  private audioEl: HTMLAudioElement | null = null;
  private pcId: string | null = null;
  private canSendCandidates = false;
  private pendingCandidates: RTCIceCandidateInit[] = [];
  private state: VoiceState = "idle";
  private muted = false;

  constructor({ ticketId, onStateChange }: VoiceCallOptions) {
    this.ticketId = ticketId;
    this.onStateChange = onStateChange;
  }

  private setState(state: VoiceState, detail?: string): void {
    this.state = state;
    this.onStateChange?.(state, detail);
  }

  async start(): Promise<void> {
    if (this.state === "connecting" || this.state === "live") {
      return;
    }
    this.setState("connecting");
    try {
      if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
        throw new Error("This browser does not expose a microphone to the page.");
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      this.stream = stream;

      const audioEl = document.createElement("audio");
      audioEl.autoplay = true;
      this.audioEl = audioEl;

      const pc = new RTCPeerConnection({
        iceServers: [{ urls: "stun:stun.l.google.com:19302" }],
      });
      this.pc = pc;

      pc.ontrack = (event) => {
        audioEl.srcObject = event.streams[0] ?? null;
        void audioEl.play().catch(() => undefined);
      };
      pc.onicecandidate = (event) => {
        if (!event.candidate) {
          return;
        }
        const candidate = event.candidate.toJSON();
        if (this.canSendCandidates && this.pcId) {
          void this.sendCandidate(candidate);
        } else {
          this.pendingCandidates.push(candidate);
        }
      };
      pc.onconnectionstatechange = () => {
        if (!this.pc) {
          return;
        }
        if (this.pc.connectionState === "connected") {
          this.setState("live");
        } else if (this.pc.connectionState === "failed") {
          this.setState("error", "The voice connection failed. Please try again.");
          this.stop();
        } else if (this.pc.connectionState === "disconnected") {
          this.stop();
        }
      };

      const audioTrack = stream.getAudioTracks()[0];
      pc.addTransceiver(audioTrack, { direction: "sendrecv" });
      // SmallWebRTCTransport negotiates both transceivers; audio is what we use.
      pc.addTransceiver("video", { direction: "sendrecv" });

      await pc.setLocalDescription(await pc.createOffer());
      const offer = pc.localDescription;
      if (!offer) {
        throw new Error("Could not create a WebRTC offer.");
      }

      const response = await fetch(`${VOICE_API_URL}/api/offer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sdp: offer.sdp,
          type: offer.type,
          request_data: { ticketId: this.ticketId },
        }),
      });
      if (!response.ok) {
        throw new Error(await readErrorDetail(response));
      }
      const answer = (await response.json()) as OfferAnswer;
      this.pcId = answer.pc_id;
      await pc.setRemoteDescription({ type: answer.type, sdp: answer.sdp });
      this.canSendCandidates = true;
      for (const candidate of this.pendingCandidates) {
        await this.sendCandidate(candidate);
      }
      this.pendingCandidates = [];
    } catch (error) {
      if (this.state !== "error") {
        this.setState("error", error instanceof Error ? error.message : String(error));
      }
      this.cleanup();
    }
  }

  private async sendCandidate(candidate: RTCIceCandidateInit): Promise<void> {
    if (!this.pcId) {
      return;
    }
    try {
      await fetch(`${VOICE_API_URL}/api/offer`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          pc_id: this.pcId,
          candidates: [
            {
              candidate: candidate.candidate,
              sdp_mid: candidate.sdpMid,
              sdp_mline_index: candidate.sdpMLineIndex,
            },
          ],
        }),
      });
    } catch {
      // ICE candidate delivery is best-effort; the session may still connect.
    }
  }

  stop(): void {
    const wasActive = this.state === "connecting" || this.state === "live";
    this.cleanup();
    if (wasActive || this.state !== "ended") {
      this.setState("ended");
    }
  }

  /** Mute/unmute the local microphone without tearing down the call. */
  setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.stream) {
      for (const track of this.stream.getAudioTracks()) {
        track.enabled = !muted;
      }
    }
  }

  private cleanup(): void {
    this.canSendCandidates = false;
    this.pcId = null;
    this.pendingCandidates = [];
    this.muted = false;
    if (this.pc) {
      this.pc.onconnectionstatechange = null;
      this.pc.onicecandidate = null;
      this.pc.ontrack = null;
      this.pc.close();
      this.pc = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    if (this.audioEl) {
      this.audioEl.srcObject = null;
      this.audioEl = null;
    }
  }
}
