export interface HybridRef {
  scene_json_url: string;
  splat_url: string;
}

export interface PhotoEntry {
  id: string;
  title: string;
  width: number;
  height: number;
  focal_px: number;
  mini_cloud: string;
  full_cloud: string;
  hybrid: HybridRef | null;
}

export interface PlaceEntry {
  id: string;
  name: string;
  region: string;
  lat: number;
  lon: number;
  description?: string;
  photos: PhotoEntry[];
}

export interface ArcEntry {
  from: string;
  to: string;
}

export interface DefaultView {
  lat: number;
  lon: number;
  distance: number;
}

export interface Manifest {
  version: number;
  generated_at: string;
  default_view: DefaultView;
  arcs: ArcEntry[];
  places: PlaceEntry[];
}
