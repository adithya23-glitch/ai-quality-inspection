# DevOps Setup: Jenkins + Docker + SonarQube

This project ships with a ready pipeline:

```
GitHub push -> Jenkins -> pytest -> SonarQube analysis -> Quality Gate
            -> Docker image build -> container smoke test
```

Files involved:

| File | Purpose |
|---|---|
| `Jenkinsfile` | The pipeline definition Jenkins runs |
| `Dockerfile` | Builds the app image (`ai-quality-inspection`) |
| `docker-compose.yml` | Runs app + Jenkins + SonarQube locally in one command |
| `sonar-project.properties` | SonarQube project settings |

## Option A: Run everything locally with Docker Compose

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows/macOS) or Docker Engine (Linux).

```bash
docker compose up -d
```

Then open:

- App: http://localhost:5000
- Jenkins: http://localhost:8080
- SonarQube: http://localhost:9000 (first login `admin` / `admin`, it will ask you to change the password)

Jenkins first-run unlock password:

```bash
docker exec jenkins cat /var/jenkins_home/secrets/initialAdminPassword
```

Note: SonarQube needs at least ~2 GB free RAM. On Linux you may also need
`sudo sysctl -w vm.max_map_count=524288` before it will start.

## Option B: Use existing Jenkins / SonarQube servers

Skip the compose file and point your existing servers at this repo using the
configuration below.

## Configure SonarQube

1. Log in to SonarQube, go to **My Account > Security** and generate a token.
   Keep it private; never commit it to Git.
2. (Optional, for the Quality Gate stage) Go to
   **Administration > Configuration > Webhooks** and add:
   `http://<jenkins-host>:8080/sonarqube-webhook/`

## Configure Jenkins

1. Install plugins (**Manage Jenkins > Plugins**):
   Pipeline, Git, Docker Pipeline, SonarQube Scanner.
2. **Manage Jenkins > System > SonarQube servers**: add a server named
   exactly `SonarQube`, with your SonarQube URL
   (use `http://sonarqube:9000` if Jenkins runs from this compose file,
   otherwise `http://localhost:9000` or your server address) and the token
   from the step above as a "Secret text" credential.
3. **Manage Jenkins > Tools > SonarQube Scanner installations**: add one
   named exactly `SonarScanner` with "Install automatically" checked.
4. Make sure the Jenkins machine can run `docker` and `python3`
   (the compose Jenkins mounts the host Docker socket; on a normal install,
   add the `jenkins` user to the `docker` group).

## Create the pipeline job

1. Jenkins home > **New Item** > name it `ai-quality-inspection` > **Pipeline**.
2. Under **Pipeline**, choose **Pipeline script from SCM**.
3. SCM: **Git**, repository URL:
   `https://github.com/adithya23-glitch/ai-quality-inspection.git`
4. Branch: `*/main`, Script Path: `Jenkinsfile`.
5. Save, then **Build Now**.

A green build means: tests passed, SonarQube analysed the code, the Docker
image built, and the container answered HTTP requests on the smoke-test port.

## Run the built image

```bash
docker run -p 5000:5000 ai-quality-inspection:latest
# open http://localhost:5000
```

Without a trained model (`runs/detect/train/weights/best.pt`) the app runs in
demo mode with labelled sample detections, same as running it directly.
