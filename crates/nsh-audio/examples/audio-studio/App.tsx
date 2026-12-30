import { computed, mount, platform, Scroll, signal, Text, View, windowSize } from "nsh";
import { Window } from "nsh/desktop";
import {
  type AudioBuffer,
  type AudioDeviceInfo,
  AudioEngine,
  AudioMixer,
  AudioWaveform,
  type SpectrumFrame,
  type WaveformPeaks,
} from "nsh-audio";
import {
  ActionButton,
  Badge,
  EmptyState,
  KeyValueRow,
  KpiCard,
  MeterBar,
  NavItem,
  SectionCard,
} from "./components";
import {
  amplitudeToDbfs,
  averageRms,
  buildSineToneWav,
  computeBandMeters,
  dbfsToPercent,
  encodePcm16Wav,
  formatDbfs,
  formatDurationMs,
  formatError,
  formatPan,
  formatSampleRate,
} from "./format";

type TabId = "overview" | "spectrum" | "mixer" | "devices";

const SAMPLE_WAV_PATH = "${pluginDir}/samples/tone.wav";
const DEFAULT_TARGET_RATE = 16_000;
const WAVEFORM_BUCKETS = 64;
const MIX_FRAMES = 1024;
const RESAMPLE_PRESETS = [8_000, 16_000, 44_100, 48_000] as const;
const FFT_SIZE_PRESETS = [512, 1024, 2048] as const;

interface StreamStats {
  sourceLabel: string;
  sampleRate: number;
  channels: number;
  durationMs: number;
  frameCount: number;
  codec: string;
}

function App() {
  const devicesAvailable = AudioEngine.devicesAvailable();
  const activeTab = signal<TabId>("overview");
  const status = signal("Idle — decode a WAV sample to inspect DSP metrics");
  const decodeSummary = signal("Decoded: none");
  const fftSummary = signal("FFT: not run");
  const mixSummary = signal("Mix: not run");
  const progress = signal(0);
  const targetRate = signal<number>(DEFAULT_TARGET_RATE);
  const fftSize = signal<number>(1024);
  const trackAGain = signal<number>(0.7);
  const trackAPan = signal<number>(-0.5);
  const trackBGain = signal<number>(0.5);
  const trackBPan = signal<number>(0.5);
  const streamStats = signal<StreamStats | null>(null);
  const peaks = signal<WaveformPeaks | null>(null);
  const spectrum = signal<SpectrumFrame | null>(null);
  const mixedPeaks = signal<WaveformPeaks | null>(null);
  const devices = signal<AudioDeviceInfo[]>([]);
  const deviceStatus = signal(
    devicesAvailable ? "Hardware device enumeration enabled" : "Pure-Rust DSP mode (device feature disabled)",
  );

  let sourceBuffer: AudioBuffer | null = null;

  const ensureDecodedBuffer = (): AudioBuffer => {
    if (sourceBuffer) {
      return sourceBuffer;
    }
    let decoded: AudioBuffer;
    let sourceLabel: string;
    try {
      decoded = AudioEngine.decodeFile(SAMPLE_WAV_PATH);
      sourceLabel = "file";
    } catch {
      const generated = buildSineToneWav(440, 8_000, 0.15);
      decoded = AudioEngine.decodeBytes(generated, "wav");
      sourceLabel = "memory";
    }
    sourceBuffer = decoded;
    const info = decoded.info;
    const wf = decoded.waveform(WAVEFORM_BUCKETS);
    peaks.set(wf);
    spectrum.set(null);
    streamStats.set({
      sourceLabel,
      sampleRate: info.sampleRate,
      channels: info.channels,
      durationMs: info.durationMs,
      frameCount: info.frameCount,
      codec: info.codec,
    });
    decodeSummary.set(
      `Decoded (${sourceLabel}): ${info.sampleRate}Hz · ${info.channels}ch · ${Math.round(info.durationMs)}ms · ${info.frameCount} frames`,
    );
    status.set(`Decoded WAV (${sourceLabel}) · buckets=${wf.buckets.length} · peak=${wf.peak.toFixed(2)}`);
    return decoded;
  };

  const decodeWav = () => {
    sourceBuffer = null;
    try {
      ensureDecodedBuffer();
    } catch (err) {
      status.set(`Decode failed: ${formatError(err)}`);
    }
  };

  const runResampleAndFft = (rateOverride?: number, fftOverride?: number) => {
    try {
      const rate = rateOverride ?? targetRate();
      const size = fftOverride ?? fftSize();
      const source = ensureDecodedBuffer();
      const resampled = source.resample(rate);
      const offset = resampled.info.frameCount > size + 256 ? 256 : 0;
      const frame = resampled.spectrumAt(offset, size);

      let maxBin = 1;
      let maxDb = Number.NEGATIVE_INFINITY;
      for (let i = 1; i < frame.magnitudesDb.length; i += 1) {
        if (frame.magnitudesDb[i] > maxDb) {
          maxDb = frame.magnitudesDb[i];
          maxBin = i;
        }
      }

      const wf = resampled.waveform(WAVEFORM_BUCKETS);
      targetRate.set(rate);
      fftSize.set(size);
      peaks.set(wf);
      spectrum.set(frame);
      streamStats.set({
        sourceLabel: "resampled",
        sampleRate: resampled.info.sampleRate,
        channels: resampled.info.channels,
        durationMs: resampled.info.durationMs,
        frameCount: resampled.info.frameCount,
        codec: resampled.info.codec,
      });
      fftSummary.set(
        `FFT ${frame.fftSize} @ ${frame.sampleRate}Hz · dominant=${Math.round(frame.dominantHz)}Hz (bin ${maxBin}, ${maxDb.toFixed(1)} dB)`,
      );
      status.set(
        `Resampled to ${resampled.info.sampleRate}Hz and computed ${frame.magnitudesDb.length} FFT bins`,
      );
    } catch (err) {
      status.set(`Resample/FFT failed: ${formatError(err)}`);
    }
  };

  const mixTwoTracks = () => {
    try {
      const rate = targetRate();
      const trackA = ensureDecodedBuffer();
      const harmonyWav = buildSineToneWav(880, rate, 0.15);
      const trackB = AudioEngine.decodeBytes(harmonyWav, "wav");

      const mixer = new AudioMixer(rate);
      mixer.addTrack(trackA, trackAGain(), trackAPan());
      mixer.addTrack(trackB, trackBGain(), trackBPan());

      const trackCount = mixer.trackCount;
      const rendered = mixer.renderFrames(MIX_FRAMES);
      const mixedWav = encodePcm16Wav(rendered, rate, 2);
      const mixedBuffer = AudioEngine.decodeBytes(mixedWav, "wav");
      const wf = mixedBuffer.waveform(WAVEFORM_BUCKETS);

      peaks.set(wf);
      mixedPeaks.set(wf);
      spectrum.set(null);
      streamStats.set({
        sourceLabel: "mixed",
        sampleRate: mixedBuffer.info.sampleRate,
        channels: mixedBuffer.info.channels,
        durationMs: mixedBuffer.info.durationMs,
        frameCount: mixedBuffer.info.frameCount,
        codec: mixedBuffer.info.codec,
      });
      mixSummary.set(
        `Mixed ${trackCount} tracks -> ${MIX_FRAMES} stereo frames · buckets=${wf.buckets.length} · peak=${wf.peak.toFixed(2)}`,
      );
      status.set(`Mixed ${trackCount} tracks (${rendered.length} samples)`);
    } catch (err) {
      status.set(`Mix failed: ${formatError(err)}`);
    }
  };

  const refreshDevices = () => {
    try {
      const list = AudioEngine.listDevices();
      devices.set(list);
      deviceStatus.set(`Enumerated ${list.length} host audio device(s)`);
    } catch (err) {
      devices.set([]);
      deviceStatus.set(`Device enumeration unavailable: ${formatError(err)}`);
    }
  };

  const advanceProgress = () => {
    const next = progress() >= 0.99 ? 0 : Math.min(1, Number((progress() + 0.25).toFixed(2)));
    progress.set(next);
    status.set(`Playback cursor advanced to ${Math.round(next * 100)}%`);
  };

  const setCursor = (value: number) => {
    progress.set(value);
    status.set(`Playback cursor set to ${Math.round(value * 100)}%`);
  };

  const isCompact = computed(() => windowSize().width < (platform.desktop ? 720 : 900));
  const canvasWidth = computed(() => Math.max(260, Math.min(620, windowSize().width - (isCompact() ? 64 : 300))));

  const tabs = (): Array<{ id: TabId; label: string; count?: string }> => {
    const spec = spectrum();
    const devs = devices();
    return [
      { id: "overview", label: "Overview" },
      {
        id: "spectrum",
        label: "Spectrum & FFT",
        count: spec ? `${spec.magnitudesDb.length}` : undefined,
      },
      { id: "mixer", label: "Multi-Track Mixer", count: "2T" },
      {
        id: "devices",
        label: "Devices & Info",
        count: devicesAvailable ? `${devs.length}` : "DSP",
      },
    ];
  };

  const renderOverviewTab = () => {
    const stats = streamStats();
    const wf = peaks();
    const spec = spectrum();
    const peakDb = wf ? amplitudeToDbfs(wf.peak) : -120;
    const rmsDb = wf ? amplitudeToDbfs(averageRms(wf)) : -120;
    const bands = computeBandMeters(spec);

    return (
      <View class="gap-4">
        <View class="flex-row flex-wrap gap-3">
          <KpiCard
            title="Sample Rate"
            value={stats ? formatSampleRate(stats.sampleRate) : "Not Loaded"}
            subtitle={stats ? `${stats.sampleRate} Hz · source=${stats.sourceLabel}` : "Decode WAV to inspect"}
            badge={stats ? stats.codec : "idle"}
            badgeTone={stats ? "accent" : "neutral"}
          />
          <KpiCard
            title="Channels & Duration"
            value={stats ? `${stats.channels}ch · ${formatDurationMs(stats.durationMs)}` : "0ch · 0 ms"}
            subtitle={stats ? `${stats.frameCount} PCM frames` : "No frames decoded yet"}
            badge={stats ? (stats.channels === 2 ? "Stereo" : stats.channels === 1 ? "Mono" : `${stats.channels}ch`) : "none"}
            badgeTone={stats ? "good" : "neutral"}
          />
          <KpiCard
            title="Peak / RMS dBFS"
            value={wf ? formatDbfs(peakDb) : "-- dBFS"}
            subtitle={wf ? `RMS ${formatDbfs(rmsDb)} · peak=${wf.peak.toFixed(2)}` : "Run decode or mix"}
            badge={wf ? `${wf.buckets.length} bkt` : "0 bkt"}
            badgeTone={wf ? (peakDb > -1 ? "danger" : peakDb > -6 ? "warn" : "good") : "neutral"}
            meterPercent={wf ? dbfsToPercent(peakDb) : undefined}
          />
          <KpiCard
            title="FFT Bands"
            value={spec ? `${spec.magnitudesDb.length} bins` : "Standby"}
            subtitle={
              spec
                ? `Dominant ${Math.round(spec.dominantHz)} Hz · ${bands.length} active bands`
                : `Window ${fftSize()} @ ${formatSampleRate(targetRate())}`
            }
            badge={spec ? `${spec.fftSize}pt` : "ready"}
            badgeTone={spec ? "accent" : "neutral"}
            meterPercent={spec && bands.length > 0 ? Math.max(...bands.map((b) => b.percent)) : undefined}
          />
        </View>

        <SectionCard
          title={`Waveform Visualizer · Progress: ${Math.round(progress() * 100)}%`}
          subtitle="Interactive pure-Rust canvas peaks and playback cursor"
          badge={wf ? `${wf.buckets.length} buckets` : "empty"}
          badgeTone={wf ? "accent" : "neutral"}
        >
          <AudioWaveform
            peaks={wf}
            spectrum={spec}
            progress={progress()}
            width={canvasWidth()}
            height={104}
          />
          <View class="flex-row flex-wrap items-center gap-2 pt-1">
            <ActionButton label="0%" active={progress() === 0} onPress={() => setCursor(0)} />
            <ActionButton label="25%" active={progress() === 0.25} onPress={() => setCursor(0.25)} />
            <ActionButton label="50%" active={progress() === 0.5} onPress={() => setCursor(0.5)} />
            <ActionButton label="75%" active={progress() === 0.75} onPress={() => setCursor(0.75)} />
            <ActionButton label="Advance Progress" onPress={advanceProgress} />
          </View>
        </SectionCard>

        <View class="flex-row flex-wrap gap-3">
          <View class="min-w-[260px] flex-1">
            <SectionCard title="DSP Pipeline Telemetry" subtitle="Live stage output summaries">
              <KeyValueRow label="Status" value={status()} />
              <KeyValueRow label="Decode" value={decodeSummary()} />
              <KeyValueRow label="Spectrum" value={fftSummary()} />
              <KeyValueRow label="Mixer" value={mixSummary()} />
            </SectionCard>
          </View>
          <View class="min-w-[260px] flex-1">
            <SectionCard
              title="Quick Frequency Profile"
              subtitle="Live FFT band levels (run Resample 16kHz + FFT to populate)"
              badge={spec ? `${Math.round(spec.dominantHz)} Hz` : "standby"}
              badgeTone={spec ? "good" : "neutral"}
            >
              {bands.length === 0 ? (
                <EmptyState message="Press 'Resample 16kHz + FFT' to compute Hann-windowed spectrum bands." />
              ) : (
                bands.slice(0, 5).map((band) => (
                  <MeterBar
                    label={`${band.name} (${band.rangeLabel})`}
                    valueLabel={formatDbfs(band.peakDb)}
                    percent={band.percent}
                    tone={band.tone}
                    height={6}
                  />
                ))
              )}
            </SectionCard>
          </View>
        </View>
      </View>
    );
  };

  const renderSpectrumTab = () => {
    const spec = spectrum();
    const bands = computeBandMeters(spec);

    return (
      <View class="gap-4">
        <SectionCard
          title="Resampler & FFT Configuration"
          subtitle="Adjust target sample rate and Hann-windowed FFT size"
          badge={`${formatSampleRate(targetRate())} · ${fftSize()}pt`}
          badgeTone="accent"
        >
          <View class="gap-2">
            <Text class="text-xs font-medium text-muted-foreground">Target Sample Rate</Text>
            <View class="flex-row flex-wrap gap-2">
              {RESAMPLE_PRESETS.map((rate) => (
                <ActionButton
                  label={formatSampleRate(rate)}
                  active={targetRate() === rate}
                  onPress={() => runResampleAndFft(rate, fftSize())}
                />
              ))}
            </View>
          </View>
          <View class="gap-2">
            <Text class="text-xs font-medium text-muted-foreground">FFT Window Size</Text>
            <View class="flex-row flex-wrap gap-2">
              {FFT_SIZE_PRESETS.map((size) => (
                <ActionButton
                  label={`${size} pt`}
                  active={fftSize() === size}
                  onPress={() => runResampleAndFft(targetRate(), size)}
                />
              ))}
            </View>
          </View>
        </SectionCard>

        <SectionCard
          title="Live FFT Spectrum Bars"
          subtitle={fftSummary()}
          badge={spec ? `${spec.magnitudesDb.length} bins` : "not run"}
          badgeTone={spec ? "good" : "neutral"}
        >
          {spec ? (
            <View class="gap-3">
              <AudioWaveform
                peaks={null}
                spectrum={spec}
                progress={progress()}
                width={canvasWidth()}
                height={96}
              />
              <View class="gap-2">
                {bands.map((band) => (
                  <MeterBar
                    label={`${band.name} · ${band.rangeLabel}`}
                    valueLabel={formatDbfs(band.peakDb)}
                    percent={band.percent}
                    tone={band.tone}
                    height={7}
                  />
                ))}
              </View>
            </View>
          ) : (
            <EmptyState message="Run 'Resample 16kHz + FFT' or pick a preset above to render live spectrum bands." />
          )}
        </SectionCard>
      </View>
    );
  };

  const renderMixerTab = () => {
    const wf = mixedPeaks();

    return (
      <View class="gap-4">
        <View class="flex-row flex-wrap gap-3">
          <View class="min-w-[260px] flex-1">
            <SectionCard
              title="Track A — Primary WAV"
              subtitle="Decoded source stream routed through AudioMixer"
              badge={`Gain ${trackAGain().toFixed(1)} · ${formatPan(trackAPan())}`}
              badgeTone="accent"
            >
              <MeterBar
                label="Track A Gain"
                valueLabel={`${Math.round(trackAGain() * 100)}%`}
                percent={Math.min(100, trackAGain() * 50)}
                tone="accent"
              />
              <View class="flex-row flex-wrap gap-2">
                <ActionButton label="A Gain 0.5" active={trackAGain() === 0.5} onPress={() => trackAGain.set(0.5)} />
                <ActionButton label="A Gain 0.7" active={trackAGain() === 0.7} onPress={() => trackAGain.set(0.7)} />
                <ActionButton label="A Gain 1.0" active={trackAGain() === 1.0} onPress={() => trackAGain.set(1.0)} />
              </View>
              <View class="flex-row flex-wrap gap-2">
                <ActionButton label="A Pan L" active={trackAPan() === -0.5} onPress={() => trackAPan.set(-0.5)} />
                <ActionButton label="A Pan C" active={trackAPan() === 0} onPress={() => trackAPan.set(0)} />
                <ActionButton label="A Pan R" active={trackAPan() === 0.5} onPress={() => trackAPan.set(0.5)} />
              </View>
            </SectionCard>
          </View>
          <View class="min-w-[260px] flex-1">
            <SectionCard
              title="Track B — 880 Hz Harmony"
              subtitle="Synthesized octave tone mixed with equal-power panning"
              badge={`Gain ${trackBGain().toFixed(1)} · ${formatPan(trackBPan())}`}
              badgeTone="good"
            >
              <MeterBar
                label="Track B Gain"
                valueLabel={`${Math.round(trackBGain() * 100)}%`}
                percent={Math.min(100, trackBGain() * 50)}
                tone="good"
              />
              <View class="flex-row flex-wrap gap-2">
                <ActionButton label="B Gain 0.3" active={trackBGain() === 0.3} onPress={() => trackBGain.set(0.3)} />
                <ActionButton label="B Gain 0.5" active={trackBGain() === 0.5} onPress={() => trackBGain.set(0.5)} />
                <ActionButton label="B Gain 0.8" active={trackBGain() === 0.8} onPress={() => trackBGain.set(0.8)} />
              </View>
              <View class="flex-row flex-wrap gap-2">
                <ActionButton label="B Pan L" active={trackBPan() === -0.5} onPress={() => trackBPan.set(-0.5)} />
                <ActionButton label="B Pan C" active={trackBPan() === 0} onPress={() => trackBPan.set(0)} />
                <ActionButton label="B Pan R" active={trackBPan() === 0.5} onPress={() => trackBPan.set(0.5)} />
              </View>
            </SectionCard>
          </View>
        </View>

        <SectionCard
          title="Stereo Master Bus"
          subtitle={mixSummary()}
          badge={`${formatSampleRate(targetRate())} Stereo`}
          badgeTone={wf ? "good" : "neutral"}
        >
          <View class="flex-row flex-wrap gap-2">
            <ActionButton label="Render Stereo Mix" primary onPress={mixTwoTracks} />
          </View>
          {wf ? (
            <AudioWaveform
              peaks={wf}
              spectrum={null}
              progress={progress()}
              width={canvasWidth()}
              height={96}
            />
          ) : (
            <EmptyState message="Click 'Render Stereo Mix' or 'Mix Two Tracks' to preview the mixed stereo waveform." />
          )}
        </SectionCard>
      </View>
    );
  };

  const renderDevicesTab = () => {
    const stats = streamStats();
    const list = devices();

    return (
      <View class="gap-4">
        <SectionCard
          title="Host Audio Device Enumeration"
          subtitle={deviceStatus()}
          badge={devicesAvailable ? "cpal enabled" : "pure-Rust"}
          badgeTone={devicesAvailable ? "good" : "accent"}
        >
          <View class="flex-row flex-wrap gap-2">
            <ActionButton label="Probe Audio Devices" onPress={refreshDevices} />
          </View>
          {list.length === 0 ? (
            <EmptyState
              message={
                devicesAvailable
                  ? "No audio devices listed yet — press 'Probe Audio Devices' to query the OS host."
                  : "Compiled without the optional `device` Cargo feature. All pure-Rust DSP, decoding, resampling, FFT, and mixing remain fully operational."
              }
            />
          ) : (
            list.map((dev) => (
              <KeyValueRow
                label={dev.name}
                value={`${dev.isInput ? "IN" : ""}${dev.isInput && dev.isOutput ? "/" : ""}${dev.isOutput ? "OUT" : ""}${dev.isDefault ? " · default" : ""}`}
              />
            ))
          )}
        </SectionCard>

        <SectionCard title="Active Stream Metadata" subtitle="Technical descriptor from libaudio">
          <KeyValueRow label="Sample Path" value={SAMPLE_WAV_PATH} />
          <KeyValueRow label="Codec" value={stats ? stats.codec : "N/A"} />
          <KeyValueRow label="Sample Rate" value={stats ? `${stats.sampleRate} Hz` : "N/A"} />
          <KeyValueRow label="Channels" value={stats ? `${stats.channels}` : "N/A"} />
          <KeyValueRow label="Frame Count" value={stats ? `${stats.frameCount}` : "N/A"} />
          <KeyValueRow label="Duration" value={stats ? formatDurationMs(stats.durationMs) : "N/A"} />
        </SectionCard>
      </View>
    );
  };

  const renderContent = () => {
    switch (activeTab()) {
      case "overview":
        return renderOverviewTab();
      case "spectrum":
        return renderSpectrumTab();
      case "mixer":
        return renderMixerTab();
      case "devices":
        return renderDevicesTab();
    }
  };

  return (
    <View class="flex-1 bg-background">
      <View class="border-b border-border bg-card px-5 py-3.5 gap-3">
        <View class="flex-row flex-wrap items-center justify-between gap-2">
          <View class="gap-0.5 flex-1 min-w-[220px]">
            <View class="flex-row items-center gap-2">
              <Text class="text-lg font-semibold text-foreground">Audio DSP & Waveform Studio</Text>
              <Badge
                label={devicesAvailable ? "Device I/O" : "Pure-Rust DSP"}
                tone={devicesAvailable ? "good" : "accent"}
              />
            </View>
            <Text class="text-xs text-muted-foreground">{status()}</Text>
          </View>
          <View class="flex-row flex-wrap items-center gap-2">
            <ActionButton label="Decode WAV" primary onPress={decodeWav} />
            <ActionButton label="Resample 16kHz + FFT" onPress={() => runResampleAndFft(DEFAULT_TARGET_RATE, 1024)} />
            <ActionButton label="Mix Two Tracks" onPress={mixTwoTracks} />
          </View>
        </View>
      </View>

      {isCompact() ? (
        <View class="flex-1">
          <View class="border-b border-border bg-card/60 px-4 py-2">
            <View class="flex-row flex-wrap gap-1.5">
              {tabs().map((tab) => (
                <NavItem
                  label={tab.label}
                  count={tab.count}
                  active={activeTab() === tab.id}
                  compact
                  onPress={() => activeTab.set(tab.id)}
                />
              ))}
            </View>
          </View>
          <Scroll class="flex-1">
            <View class="p-4 pb-[env(safe-area-inset-bottom)]">{renderContent()}</View>
          </Scroll>
        </View>
      ) : (
        <View class="flex-1 flex-row">
          <View class="w-56 border-r border-border bg-card/50 p-3 gap-1.5">
            <Text class="px-2 pb-1 text-[11px] font-semibold text-muted-foreground">WORKBENCH</Text>
            {tabs().map((tab) => (
              <NavItem
                label={tab.label}
                count={tab.count}
                active={activeTab() === tab.id}
                compact={false}
                onPress={() => activeTab.set(tab.id)}
              />
            ))}
          </View>
          <Scroll class="flex-1">
            <View class="p-5">{renderContent()}</View>
          </Scroll>
        </View>
      )}
    </View>
  );
}

mount(() => (
  <Window id="main" title="nsh-audio Studio Example" width={980} height={680}>
    {App}
  </Window>
));
