import { useState } from "react";
import { ChevronDown, ListMusic, RotateCcw, Trash2 } from "lucide-react";
import type { AmbientId, Library, ProfileId, Snapshot, Track } from "../contracts";

type Genre = ProfileId | "ambient";
type Filter = Genre | "全部" | "removed";
interface LibraryRow {
  target: ProfileId | AmbientId;
  title: string;
  track: Track | null;
}
interface LibraryGroup {
  id: Genre;
  name: string;
  count: number;
  rows: LibraryRow[];
}

function groupLibrary(library: Library | undefined, state: Snapshot, removedUrls: Set<string>): LibraryGroup[] {
  if (!library) return [];
  const owners = new Map<string, { profile: ProfileId; track: Track }>();
  const tracksByProfile = new Map<ProfileId, Track[]>();
  function collect(profile: ProfileId, tracks: Track[]) {
    if (!tracks.length) return;
    if (!tracksByProfile.has(profile)) tracksByProfile.set(profile, []);
    for (const track of tracks) {
      if (removedUrls.has(track.url)) continue;
      // Keep a shared URL in its playing or queued profile when it has several owners.
      const preferred = track.url === state.current_track?.url ? state.current_profile
        : track.url === state.next_track?.url ? state.next_track_profile : null;
      const owner = owners.get(track.url);
      if (!owner || (profile === preferred && owner.profile !== profile))
        owners.set(track.url, { profile, track });
    }
  }
  for (const edge of state.synapses)
    if (edge.to !== "SILENCE" && edge.custom_tracks) collect(edge.to, edge.custom_tracks);
  for (const profile of library.profiles) collect(profile.id, profile.tracks);
  for (const { profile, track } of owners.values()) tracksByProfile.get(profile)!.push(track);

  const groups: LibraryGroup[] = library.profiles.map(({ id, name }) => {
    const tracks = tracksByProfile.get(id);
    const count = tracks?.length ?? 0;
    const rows = count
      ? tracks!.map((track) => ({ target: id, title: track.title, track }))
      : [{ target: id, title: `合成声场 · ${name}`, track: null }];
    return { id, name, count, rows };
  });
  groups.push({
    id: "ambient",
    name: "自然环境音",
    count: library.ambient.length,
    rows: library.ambient.map((layer) => ({
      target: layer.id, title: layer.name, track: layer.tracks[0] ?? null,
    })),
  });
  return groups;
}

interface Props {
  state: Snapshot;
  library?: Library;
  online: boolean;
  ambientLayer: AmbientId | null;
  sourceFor: (track: Track | null, channel: "music" | "ambient") => "NCM" | "本地" | "合成";
  playTrack: (profile: ProfileId, track: Track | null) => void;
  removeTrack: (track: Track) => void;
  restoreTracks: (trackUrl?: string) => void;
  toggleAmbient: (id: AmbientId) => void;
}

export default function LibraryDrawer({
  state, library, online, ambientLayer, sourceFor, playTrack, removeTrack, restoreTracks, toggleAmbient,
}: Props) {
  const [open, setOpen] = useState(false);
  const [filter, setFilter] = useState<Filter>("全部");
  const removedTracks = library?.removed_tracks ?? [];
  const removedUrls = new Set(removedTracks.map((t) => t.url));
  const groups = groupLibrary(library, state, removedUrls);
  const songCount = groups.reduce((sum, group) => sum + (group.id === "ambient" ? 0 : group.count), 0);
  const activeFilter: Filter = filter === "removed" && !removedTracks.length ? "全部" : filter;

  const renderRow = ({ target, title, track }: LibraryRow) => {
    const isAmbient = target === "rain" || target === "campfire";
    const removable = !isAmbient && track !== null;
    const enabled = ambientLayer === target;
    const current = target === state.current_profile && track?.url === state.current_track?.url;
    const queued = track ? track.url === state.next_track?.url
      : target === state.next_track_profile && !state.next_track;
    const source = sourceFor(track, isAmbient ? "ambient" : "music");
    let status = "";
    if (isAmbient) status = enabled ? "叠加中" : "未开启";
    else if (current) status = state.playing ? "正在播放" : "已暂停";
    else if (queued) status = "待播";
    return (
      <li key={isAmbient ? target : track?.url ?? target} className="library-item">
        <button type="button" className="library-row" title={title} disabled={!online}
          aria-current={current || undefined} aria-pressed={isAmbient ? enabled : undefined}
          onClick={() => isAmbient ? toggleAmbient(target) : playTrack(target, track)}>
          <span className="library-title">{title}</span>
          <span className="library-source">{source}</span>
          {!isAmbient && track?.preview && source !== "合成" && <span className="library-tag">试听</span>}
          {status && <span className="library-status">{status}</span>}
        </button>
        {removable && (
          <button
            type="button"
            className="library-remove"
            disabled={!online}
            title="移出曲库"
            aria-label={`移出 ${title}`}
            onClick={() => removeTrack(track)}
          >
            <Trash2 size={13} />
          </button>
        )}
      </li>
    );
  };

  const summary = !library
    ? "载入中"
    : songCount
      ? `共 ${songCount} 首` + (removedTracks.length ? ` · 已移出 ${removedTracks.length}` : "")
      : removedTracks.length
        ? `合成兜底 · 已移出 ${removedTracks.length}`
        : "合成声场兜底";

  return (
    <>
      <button type="button" className="library-toggle" disabled={!library}
        aria-expanded={open} aria-controls="player-library" onClick={() => setOpen(!open)}>
        <ListMusic size={15} /> 曲库列表 <span>· {summary}</span>
        <ChevronDown size={14} className="library-chevron" />
      </button>
      <div id="player-library" hidden={!open}>
        {open && <>
          <div className="library-filters" role="group" aria-label="按音乐大类筛选">
            <button type="button" aria-pressed={activeFilter === "全部"} onClick={() => setFilter("全部")}>
              全部 <small>{songCount}</small>
            </button>
            {groups.map(({ id, name, count }) => (
              <button type="button" key={id} aria-pressed={activeFilter === id} onClick={() => setFilter(id)}
                className={state.playing && (id === state.current_profile || (id === "ambient" && ambientLayer))
                  ? "has-playback" : undefined}>
                {name} <small>{count}</small>
              </button>
            ))}
            {removedTracks.length > 0 && (
              <button type="button" className="removed-filter" aria-pressed={activeFilter === "removed"}
                onClick={() => setFilter("removed")}>
                已移出 <small>{removedTracks.length}</small>
              </button>
            )}
          </div>
          <div className="library-scroll" key={activeFilter}>
            {activeFilter === "removed" ? (
              <section aria-label="已移出曲目" className="library-group">
                <div className="library-group-head">
                  <h3>已移出曲库 · 刷新与同步不会自动加回</h3>
                  <button type="button" className="library-restore-all" disabled={!online}
                    onClick={() => restoreTracks()}>
                    <RotateCcw size={11} /> 全部恢复
                  </button>
                </div>
                <ul>
                  {removedTracks.map((item) => (
                    <li key={item.url} className="library-item is-removed">
                      <div className="library-row is-static" title={item.title}>
                        <span className="library-title">{item.title}</span>
                        <span className="library-source">
                          {item.url.startsWith("/api/netease/stream/") ? "NCM" : "本地"}
                        </span>
                        {item.preview && <span className="library-tag">试听</span>}
                      </div>
                      <button type="button" className="library-restore" disabled={!online}
                        aria-label={`恢复 ${item.title}`} onClick={() => restoreTracks(item.url)}>
                        恢复
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
            ) : (
              groups.filter(({ id }) => activeFilter === "全部" || activeFilter === id).map(({ id, name, rows }) => (
                <section key={id} aria-label={name} className="library-group">
                  {activeFilter === "全部" && <h3>{name}</h3>}
                  <ul>{rows.map(renderRow)}</ul>
                </section>
              ))
            )}
          </div>
        </>}
      </div>
    </>
  );
}
