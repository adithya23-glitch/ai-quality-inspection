// Jenkins declarative pipeline: Test -> SonarQube -> Docker build -> smoke test
// Setup instructions: docs/DEVOPS.md
// Required Jenkins plugins: Pipeline, Git, Docker Pipeline, SonarQube Scanner
// Required Jenkins configuration:
//   - SonarQube server named "SonarQube"   (Manage Jenkins > System)
//   - SonarScanner tool named "SonarScanner" (Manage Jenkins > Tools)

pipeline {
    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '10'))
    }

    environment {
        IMAGE_NAME = 'ai-quality-inspection'
        IMAGE_TAG  = "${env.BUILD_NUMBER}"
        APP_PORT   = '5001'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Install & Test') {
            steps {
                sh '''
                    python3 -m venv .venv
                    . .venv/bin/activate
                    pip install --upgrade pip
                    pip install -r requirements.txt
                    python -m pytest tests -q --junitxml=test-results.xml
                '''
            }
            post {
                always {
                    junit allowEmptyResults: true, testResults: 'test-results.xml'
                }
            }
        }

        stage('SonarQube Analysis') {
            steps {
                script {
                    def scannerHome = tool 'SonarScanner'
                    withSonarQubeEnv('SonarQube') {
                        sh "${scannerHome}/bin/sonar-scanner"
                    }
                }
            }
        }

        stage('Quality Gate') {
            steps {
                timeout(time: 5, unit: 'MINUTES') {
                    // abortPipeline: false = report the result but keep building.
                    // Set to true once your quality gate is tuned.
                    waitForQualityGate abortPipeline: false
                }
            }
        }

        stage('Docker Build') {
            steps {
                sh "docker build -t ${IMAGE_NAME}:${IMAGE_TAG} -t ${IMAGE_NAME}:latest ."
            }
        }

        stage('Docker Smoke Test') {
            steps {
                sh '''
                    docker rm -f ai-quality-inspection-test || true
                    docker run -d --name ai-quality-inspection-test \
                        -p ${APP_PORT}:5000 ${IMAGE_NAME}:latest
                    for i in $(seq 1 30); do
                        if curl -fs http://127.0.0.1:${APP_PORT}/ > /dev/null; then
                            echo "App is up"
                            exit 0
                        fi
                        sleep 2
                    done
                    echo "App did not start in time"
                    docker logs ai-quality-inspection-test || true
                    exit 1
                '''
            }
        }

        // Optional: push to Docker Hub.
        // 1. Create a Docker Hub access token.
        // 2. In Jenkins, add it as a Username/Password credential with ID "dockerhub".
        // 3. Uncomment this stage and replace <dockerhub-username>.
        //
        // stage('Push to Docker Hub') {
        //     steps {
        //         withCredentials([usernamePassword(
        //             credentialsId: 'dockerhub',
        //             usernameVariable: 'DOCKER_USER',
        //             passwordVariable: 'DOCKER_PASS')]) {
        //             sh '''
        //                 echo "$DOCKER_PASS" | docker login -u "$DOCKER_USER" --password-stdin
        //                 docker tag ${IMAGE_NAME}:latest <dockerhub-username>/${IMAGE_NAME}:latest
        //                 docker push <dockerhub-username>/${IMAGE_NAME}:latest
        //             '''
        //         }
        //     }
        // }
    }

    post {
        always {
            sh 'docker rm -f ai-quality-inspection-test || true'
            cleanWs()
        }
        success {
            echo "Pipeline succeeded. Run the app with: docker run -p 5000:5000 ${IMAGE_NAME}:latest"
        }
        failure {
            echo 'Pipeline failed. Check the stage logs above.'
        }
    }
}
