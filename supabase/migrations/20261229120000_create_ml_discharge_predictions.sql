-- RescueOP ML backend: prediction log written by the FastAPI service on Vercel.
-- Applied to the Supabase project on 2026-12-29 (migration: create_ml_discharge_predictions).

create table if not exists public.ml_discharge_predictions (
  id uuid primary key default gen_random_uuid(),
  created_at timestamptz not null default now(),
  station text not null,
  station_known boolean not null default false,
  latitude double precision,
  longitude double precision,
  water_level_m double precision not null,
  area_m2 double precision not null,
  velocity_mps double precision not null,
  observed_at timestamptz,
  feature_hour smallint not null,
  feature_month smallint not null,
  feature_dayofyear smallint not null,
  predicted_discharge_m3s double precision not null,
  physics_discharge_m3s double precision,
  model_version text not null,
  model_name text,
  latency_ms double precision,
  client_id text,
  inputs jsonb not null default '{}'::jsonb
);

comment on table public.ml_discharge_predictions is
  'River discharge predictions served by the RescueOP FastAPI model (HistGradientBoostingRegressor trained on Delhi SW GW 2021-2025 telemetry).';

create index if not exists ml_discharge_predictions_created_at_idx
  on public.ml_discharge_predictions (created_at desc);
create index if not exists ml_discharge_predictions_station_idx
  on public.ml_discharge_predictions (station);
create index if not exists ml_discharge_predictions_model_version_idx
  on public.ml_discharge_predictions (model_version);

alter table public.ml_discharge_predictions enable row level security;

-- The Vercel function authenticates with the publishable key (role: anon).
-- It may only append predictions and read the log; updates/deletes stay denied.
revoke all on table public.ml_discharge_predictions from anon, authenticated;
grant select, insert on table public.ml_discharge_predictions to anon, authenticated;

drop policy if exists "ml_discharge_predictions_insert" on public.ml_discharge_predictions;
create policy "ml_discharge_predictions_insert"
  on public.ml_discharge_predictions
  for insert
  to anon, authenticated
  with check (true);

drop policy if exists "ml_discharge_predictions_select" on public.ml_discharge_predictions;
create policy "ml_discharge_predictions_select"
  on public.ml_discharge_predictions
  for select
  to anon, authenticated
  using (true);
