# Real-Time Vehicle Analytics Pipeline

Live RTSP video goes in. NVIDIA DeepStream detects vehicles, tracks them, classifies their color and type, and counts each one once as it crosses a virtual line. Every event is stored in PostgreSQL and shown on a React dashboard with the annotated live stream.

## Architecture

```
 traffic.mp4 / IP camera
        |  ffmpeg (RTSP push)
        v
 +-------------+  rtsp://localhost:8554/cam1   +--------------------------+
 |  MediaMTX   |------------------------------>|  DeepStream pipeline.py  |
 |  RTSP + HLS |                               |  rtspsrc -> decode       |
 +-------------+<------------------------------|  nvstreammux             |
     |   annotated: rtsp://.../annotated       |  nvinfer  detector       |
     | HLS                                     |  nvtracker NvDCF         |
     v                                         |  nvinfer  color + type   |
 +-----------+      REST (poll 2 s)            |  nvdsosd -> H.264 out    |
 |  React    |<-----------+                    |  pad probe: line count   |
 | dashboard |            |                    +------------+-------------+
 +-----------+     +------+------+                          | async batched insert
                   | Express API |                          v
                   |  port 3001  |<---------------- +--------------+
                   +-------------+    SQL queries   |  PostgreSQL  |
                                                    | detection_   |
                                                    |   events     |
                                                    +--------------+
```

## Project structure

```
docker-compose.yml        MediaMTX + PostgreSQL containers
mediamtx/mediamtx.yml     RTSP / HLS settings
db/init.sql               table + indexes (applied automatically on first start)
deepstream/
  pipeline.py             GStreamer pipeline and the per-frame probe
  counter.py              line-crossing math
  db_writer.py            background batch writer for PostgreSQL
  config_infer_primary.txt   vehicle detector
  config_infer_color.txt     color classifier
  config_infer_vtype.txt     vehicle type classifier
api/                      Express REST API
dashboard/                Vite + React dashboard
scripts/publish_video.sh  loops a video file into MediaMTX as a fake camera
engines/                  TensorRT engines are cached here after the first run
```

## Prerequisites (Ubuntu 22.04 + NVIDIA GPU)

Versions for DeepStream 7.0: NVIDIA driver 535.x, CUDA 12.2, TensorRT 8.6, GStreamer 1.20. If you use another DeepStream release, follow its compatibility table in the NVIDIA docs.

**1. System packages**
```bash
sudo apt update
sudo apt install -y build-essential git curl wget ffmpeg unzip \
  python3 python3-pip python3-dev python3-gi python3-gst-1.0 \
  libgirepository1.0-dev libcairo2-dev \
  libssl3 libssl-dev libjansson4 libyaml-cpp-dev libglib2.0-dev \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev libgstrtspserver-1.0-0 \
  gstreamer1.0-tools gstreamer1.0-libav gstreamer1.0-rtsp \
  gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly
```
`gstreamer1.0-rtsp` provides `rtspclientsink`, used to publish the annotated video.

**2. NVIDIA driver, CUDA, TensorRT.** Install following NVIDIA's guides, then check:
```bash
nvidia-smi
nvcc --version
```

**3. DeepStream SDK 7.0.** Download the `.deb` from https://developer.nvidia.com/deepstream-sdk, then:
```bash
sudo apt install ./deepstream-7.0_7.0.0-1_amd64.deb
ls /opt/nvidia/deepstream/deepstream/samples/models   # Primary_Detector, Secondary_CarColor, ...
```
The models used here ship with DeepStream, so no separate model download is needed.

**4. DeepStream Python bindings (pyds).** Download the wheel matching your DeepStream version from https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases then:
```bash
pip3 install ./pyds-*.whl
python3 -c "import pyds; print('pyds ok')"
```

**5. Docker** (runs PostgreSQL and MediaMTX)
```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER      # log out and back in afterwards
docker compose version
```

**6. PostgreSQL client tools** (optional, to inspect the data): `sudo apt install -y postgresql-client`.
To run PostgreSQL natively instead of Docker: `sudo apt install -y postgresql`, create user `vision` / password `vision` and database `vehicles`, then run `psql ... -f db/init.sql`.

**7. Node.js 20**
```bash
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt install -y nodejs
node --version
```

## Running it

Use one terminal per step, in this order.

**1. PostgreSQL + MediaMTX**
```bash
docker compose up -d
docker ps        # vt-postgres and vt-mediamtx should be Up
```

**2. Fake camera** (any traffic video; skip if you have a real RTSP camera)
```bash
./scripts/publish_video.sh /path/to/traffic.mp4
```
Check: `ffplay rtsp://localhost:8554/cam1`

**3. DeepStream pipeline**
```bash
cd deepstream
pip3 install -r requirements.txt
python3 pipeline.py --line 100,450,1180,450
```
The first start takes a few minutes while TensorRT builds engines (cached in `engines/`). You will see log lines like `vehicle 14 crossed (in) -> in=3 out=1`.

**4. API**
```bash
cd api
npm install
npm start          # http://localhost:3001/api/health
```

**5. Dashboard**
```bash
cd dashboard
npm install
npm run dev        # http://localhost:5173
```

Useful checks:
```bash
ffplay rtsp://localhost:8554/annotated            # video with boxes
curl http://localhost:3001/api/summary
docker exec -it vt-postgres psql -U vision vehicles \
  -c "SELECT detected_at, event_type, vehicle_type, color, direction FROM detection_events ORDER BY id DESC LIMIT 10;"
```

## Configuration

**Pipeline options** (`python3 pipeline.py ...`)

| Option | Default | Meaning |
|---|---|---|
| `--source` | `rtsp://localhost:8554/cam1` | input RTSP URL (a real camera URL works here) |
| `--output` | `rtsp://localhost:8554/annotated` | where the annotated video is published |
| `--stream-id` | `cam1` | label stored with each event |
| `--line` | `100,450,1180,450` | counting line `x1,y1,x2,y2` in 1280x720 coordinates |
| `--width`, `--height` | `1280`, `720` | internal frame size; the line uses this space |
| `--dsn` or env `DATABASE_URL` | `postgresql://vision:vision@localhost:5432/vehicles` | database connection |

Place the line across the road where vehicles are fully visible. A vehicle is counted once, when the bottom-center of its box crosses. `in` means it moved from the upper/left side of the line to the lower/right side; swap the two points to flip the direction.

**Model and engine paths** (`deepstream/*.txt`)

| File | Key settings |
|---|---|
| `config_infer_primary.txt` | `model-file`, `proto-file`, `model-engine-file`, `pre-cluster-threshold` (detection confidence, default 0.25) |
| `config_infer_color.txt` | `operate-on-gie-id=1`, `operate-on-class-ids=0` (run only on cars), `classifier-threshold` |
| `config_infer_vtype.txt` | same pattern, vehicle type labels |

Delete the files in `engines/` if you change a model so the engines are rebuilt.

**Tracker.** `nvtracker` in `pipeline.py` uses the NvDCF tracker with DeepStream's sample config (`config_tracker_NvDCF_perf.yml`). A track must live `SETTLE_FRAMES` frames before its first-seen event is logged, and the counted flag per track ID guarantees one count per vehicle.

**Services**

| Setting | Where | Default |
|---|---|---|
| API port, DB URL | env `PORT`, `DATABASE_URL` | 3001, vehicles DB above |
| Dashboard stream URL | env `VITE_HLS_URL` | `http://localhost:8888/annotated/index.m3u8` |
| MediaMTX ports | `docker-compose.yml` | RTSP 8554, HLS 8888 |

## Database

Table `detection_events` (see `db/init.sql`): `id`, `detected_at`, `stream_id`, `event_type` (`first_seen` or `line_cross`), `track_id`, `vehicle_class`, `vehicle_type`, `color`, `direction` (`in`/`out`), `confidence`, bounding box columns, `frame_num`. Indexes on time and `(event_type, detected_at)` keep dashboard queries fast. Track IDs restart on every pipeline run, so they are not unique.

## API

| Endpoint | Returns |
|---|---|
| `GET /api/health` | `{ ok: true }` when the database answers |
| `GET /api/summary?range=1h` | totals, in/out, counts by color and type |
| `GET /api/timeseries?range=1h` | crossings per minute (per hour for 24h/all) |
| `GET /api/events?limit=25&range=1h` | latest events |

`range` is one of `15m`, `1h`, `24h`, `all`.

## How counting works

1. The detector finds vehicles and the NvDCF tracker gives each a stable ID.
2. Two classifiers run on the cropped vehicle boxes and attach color and type.
3. A probe on the OSD pad runs on every frame. It compares each vehicle's bottom-center point with its previous position to detect a side change of the counting line.
4. The first crossing of a track ID is counted and queued; later jitter around the line is ignored.
5. A background thread writes queued events to PostgreSQL in batches, so database latency never slows inference. If the database is down it keeps retrying.
6. The probe draws the line and live in/out totals, and the annotated video is republished to MediaMTX for the dashboard.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named pyds` | install the wheel matching your DeepStream version |
| `no element "rtspclientsink"` | `sudo apt install gstreamer1.0-rtsp` |
| Dashboard says "No stream yet" | pipeline or the fake camera is not running |
| Counts stay at 0 | the line does not cross the vehicles' path, adjust `--line` |
| Nothing in the database | check `docker ps` and the "connected to postgres" log line |
| Very slow first start | TensorRT is building engines, happens once |
