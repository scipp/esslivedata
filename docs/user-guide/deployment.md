# Deployment Configuration

## Instrument Selection

The published `esslivedata-backend` and `esslivedata-dashboard` images are not
instrument-specific. Deployment tooling must pass `--instrument <name>` to each
backend service and the dashboard. Since the application otherwise defaults to
`dummy`, deployment tooling should validate the instrument and always include
the argument explicitly.

Pin production deployments to a version tag or image digest rather than
`latest`, so that the same artifact can be promoted and rolled back across
instruments. The backend image installs every instrument extra. The dashboard
image installs the `dashboard` extra without instrument extras, since
instrument-specific processing runs in the backend services.

## Runtime Reference Data

Some instrument reduction workflows download checksum-verified lookup tables
when they are first used. The backend image sets `SCIPP_DATA_DIR` to
`/app/data/cache`. Mount a writable persistent directory at that path so the
data survives container replacement. The container runs as UID/GID 1000, so a
host-mounted directory must be writable by that identity. Deployments without
outbound network access must pre-populate this cache before starting production
workflows.

## Reduced Source Rate

At a reduced source rate, e.g. 7 Hz or 1 Hz, `event_time_zero` may still mark every tick of the 14 Hz timing system while only every `14 Hz / rate`-th tick carries a beam pulse. The backend services derive this source pulse pattern at runtime from the timing PV `TD-M:Ctrl-EVR-1:EvtNiAcqStCnt-I`, which counts the pulses sent to the target. It is subscribed as an f144 log stream on instruments that declare it in their stream mapping. Event data are rebinned to the beam pulses before they are processed, the default time-of-arrival histogram spans one source period, and the wavelength lookup table is built for that period. Every job that receives event data starts over when the pattern changes, as on a run transition, since data of two patterns cannot be combined. No restart is needed.

A wrongly reduced rate is worse than 14 Hz, which is what the services did before they knew of reduced rates. The services therefore fall back to 14 Hz whenever the evidence is insufficient or unclear:

- Only the spacings of the newest 11 updates (10 spacings) count. Until a service has seen that many, e.g. if the stream is not published, the rate is 14 Hz. At 1 Hz this takes 10 s.
- A spacing more than a quarter tick away from a whole number of ticks, or shorter than one tick, contradicts any pattern: 14 Hz, and a `source_pulses_unclear` warning.
- The number of ticks per pulse is the largest whole number of ticks that all 10 spacings are multiples of. A missing update, e.g. after a beam trip, is a multiple of it and does not change it. A new rate takes effect once 10 consecutive spacings establish it, for example after a change of the source rate.
- More than half of the spacings must equal that number of ticks. Otherwise the spacings are unclear: 14 Hz, and a `source_pulses_unclear` warning. This also happens for a few pulses while the rate changes.
- If the stream goes silent, the last pattern holds. After 60 s of event data without an update (measured in `event_time_zero`, not wall clock) the service logs one `source_pulses_stream_silent` warning.

Each change of the pattern is logged as `source_pulses_changed`, with the rate, the reference pulse and the reason. As long as the beam stays on the same ticks the pattern does not change, so a constant rate does not reset jobs.

The lookup table covers wavelengths up to 15 Å by default. At a reduced source rate slower neutrons can reach the detectors, so raise the upper end of its *Source wavelength range* parameter if they matter. The size of the table is proportional to the source period: with the default *Time resolution* of 250 µs it has 4000 time bins at 1 Hz and 40000 at one pulse every 10 s. Coarsen the time resolution for periods of several seconds.

To fix the pattern instead, e.g. for an instrument without the timing stream, set two variables for every backend service of the instrument. They take precedence over the timing stream, which is then ignored:

| Variable | Value |
|---|---|
| `LIVEDATA_SOURCE_RATE` | Source pulse rate in Hz, 14 Hz divided by a whole number, e.g. `7` or `1`. Default `14` |
| `LIVEDATA_SOURCE_PULSE_REFERENCE` | `event_time_zero` of any one beam pulse, as an ISO 8601 UTC date-time, e.g. `2026-11-30T08:00:00.0`. Required if the rate is below 14 Hz |

Services fail at startup if the values are malformed. Changing them requires a restart of the services.

## Dashboard Authentication

The dashboard supports OAuth login through an OpenID Connect provider such as PING. Without OAuth configured it runs **without any login**, which is intended for local development only. The published image sets `LIVEDATA_REQUIRE_LOGIN=1`, so it refuses to start without OAuth; set it to empty to run that image without login.

Register a client with the provider using the authorization code flow and `client_secret_post` authentication. Then set these variables at runtime, never in the `Dockerfile`, as the images are published:

| Variable | Value |
|---|---|
| `PANEL_OAUTH_PROVIDER` | `generic` |
| `PANEL_OAUTH_KEY` | Client ID |
| `PANEL_OAUTH_SECRET` | Client secret |
| `PANEL_OAUTH_REDIRECT_URI` | Redirect URI registered with the provider, such as `https://<dashboard-host>/oauth-redirect` |
| `PANEL_OAUTH_SCOPE` | `openid,profile` |
| `PANEL_OAUTH_JWT_USER` | Token claim used as the username. At ESS: `sub`, as PING returns no email |
| `LIVEDATA_OAUTH_DISCOVERY_URL` | At ESS: `https://login.ess.eu/.well-known/openid-configuration` |
| `PANEL_COOKIE_SECRET` | Long random value |
| `PANEL_OAUTH_ENCRYPTION` | Output of `panel oauth-secret` |
| `BOKEH_ALLOW_WS_ORIGIN` | The dashboard's public hostname. Required: the image's default `*` is refused when login is enabled |

Serve the dashboard through an HTTPS proxy that also forwards WebSocket connections.

If the host reaches the provider only through an outbound proxy, set `HTTPS_PROXY` in the container. Both the startup discovery request and the token request on login use it.

The dashboard refuses to start if this configuration is incomplete, or if the provider cannot be reached at startup.

### Dashboard password

OAuth admits every account the provider accepts for the client, at ESS every employee. To keep the number of people watching a dashboard small (every open dashboard costs the server time), set `LIVEDATA_DASHBOARD_PASSWORD` to a password that the instrument team hands out. After the login the dashboard then asks for it once per browser and user. It asks again after 30 days, after a different user logged in on the browser, or after the password changed. Changing the password needs a restart of the dashboard. Without the variable there is no password; set without OAuth, the dashboard refuses to start.

There are no access levels: everyone who got in has full control of the dashboard.

## Kafka TLS in Containers

When a container connects to Kafka with `KAFKA_SECURITY_PROTOCOL=SSL` or
`SASL_SSL`, set `KAFKA_SSL_CA_LOCATION` to the certificate path inside the
container. The deployment must also mount the CA certificate read-only at that
same path. Setting the environment variable alone does not make the host file
available in the container.

For example, the relevant Compose configuration is:

```yaml
services:
  livedata:
    environment:
      KAFKA_SECURITY_PROTOCOL: SASL_SSL
      KAFKA_SSL_CA_LOCATION: /etc/esslivedata/kafka-ca.pem
    volumes:
      - /host/path/kafka-ca.pem:/etc/esslivedata/kafka-ca.pem:ro
```

The CA variable and mount are not required for `PLAINTEXT` or
`SASL_PLAINTEXT` connections.

## Dashboard Configuration Persistence

The ESSlivedata dashboard stores user configurations (workflow settings, plotter configurations, etc.) locally on disk to preserve settings across restarts.

### Configuration Directory

Dashboard configurations are stored in a per-instrument configuration directory. By default, this directory is resolved as follows:

1. If `LIVEDATA_CONFIG_DIR` environment variable is set, use `$LIVEDATA_CONFIG_DIR/<instrument>/`
2. Otherwise, use the platform-specific user config directory (e.g., `~/.config/esslivedata/<instrument>/` on Linux)

The platform-specific directory is determined using the `platformdirs` library, which follows standard conventions for each operating system (XDG on Linux, AppData on Windows, etc.).

### Example: Setting a Custom Configuration Directory

To store configurations in a custom location, set the `LIVEDATA_CONFIG_DIR` environment variable:

```sh
export LIVEDATA_CONFIG_DIR=/var/lib/esslivedata/configs
python -m ess.livedata.dashboard.reduction --instrument dummy
```

This will store all dashboard configurations for the `dummy` instrument in `/var/lib/esslivedata/configs/dummy/`.

### Configuration Files

The configuration directory contains YAML files for different types of configurations:

- `workflow_configs.yaml`: Workflow parameter settings
- `plotter_configs.yaml`: Plotter/visualization configurations

Each file is automatically created and managed by the dashboard. Configurations are persisted after each modification using atomic file operations (write to temp file, then rename) to prevent corruption if the process crashes during a write.
