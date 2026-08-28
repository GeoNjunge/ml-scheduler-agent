terraform {
  required_version = ">= 1.3.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

# -----------------------------------------------------------------------------
# 1. Enable Required GCP Service APIs
# -----------------------------------------------------------------------------
resource "google_project_service" "apis" {
  for_each = toset([
    "run.googleapis.com",
    "firestore.googleapis.com",
    "pubsub.googleapis.com",
    "workflows.googleapis.com",
    "compute.googleapis.com",
    "iam.googleapis.com",
    "artifactregistry.googleapis.com",
  ])
  project            = var.project_id
  service            = each.key
  disable_on_destroy = false
}

# -----------------------------------------------------------------------------
# 2. Least-Privilege IAM Service Account
# -----------------------------------------------------------------------------
resource "google_service_account" "scheduler_sa" {
  account_id   = "ml-scheduler-sa"
  display_name = "Autonomous ML Scheduler Runtime SA"
  description  = "Least-privilege runtime identity for Autonomous ML Workload Scheduler"
  project      = var.project_id
}

resource "google_project_iam_member" "sa_roles" {
  for_each = toset([
    "roles/datastore.user",
    "roles/pubsub.editor",
    "roles/workflows.invoker",
    "roles/compute.viewer",
  ])
  project = var.project_id
  role    = each.key
  member  = "serviceAccount:${google_service_account.scheduler_sa.email}"
}

# -----------------------------------------------------------------------------
# 3. Cloud Pub/Sub Topic & Subscription
# -----------------------------------------------------------------------------
resource "google_pubsub_topic" "events_topic" {
  name    = var.pubsub_topic_name
  project = var.project_id
  depends_on = [google_project_service.apis]
}

resource "google_pubsub_subscription" "events_sub" {
  name                 = "${var.pubsub_topic_name}-sub"
  topic                = google_pubsub_topic.events_topic.name
  project              = var.project_id
  ack_deadline_seconds = 60
  depends_on           = [google_pubsub_topic.events_topic]
}

# -----------------------------------------------------------------------------
# 4. Cloud Firestore Native Database
# -----------------------------------------------------------------------------
resource "google_firestore_database" "default_db" {
  project     = var.project_id
  name        = "(default)"
  location_id = var.region
  type        = "FIRESTORE_NATIVE"
  depends_on  = [google_project_service.apis]
}

# -----------------------------------------------------------------------------
# 5. Cloud Workflows Definition
# -----------------------------------------------------------------------------
resource "google_workflows_workflow" "reschedule_workflow" {
  name            = var.workflow_name
  region          = var.region
  project         = var.project_id
  description     = "Deterministic multi-step workload preemption and allocation workflow"
  service_account = google_service_account.scheduler_sa.id
  source_contents = file("${path.module}/../src/scheduler/workflows/yaml/multi_step_reschedule.workflows.yaml")
  depends_on      = [google_project_service.apis, google_service_account.scheduler_sa]
}

# -----------------------------------------------------------------------------
# 6. Cloud Run v2 Service (FastAPI Dashboard & ADK Agent)
# -----------------------------------------------------------------------------
resource "google_cloud_run_v2_service" "scheduler_service" {
  name     = var.service_name
  location = var.region
  project  = var.project_id

  template {
    service_account = google_service_account.scheduler_sa.email

    scaling {
      min_instance_count = 0
      max_instance_count = 10
    }

    containers {
      image = var.container_image

      resources {
        limits = {
          cpu    = "1000m"
          memory = "1Gi"
        }
      }

      env {
        name  = "GCP_PROJECT_ID"
        value = var.project_id
      }
      env {
        name  = "GCP_REGION"
        value = var.region
      }
      env {
        name  = "PUBSUB_TOPIC_ID"
        value = google_pubsub_topic.events_topic.name
      }
      env {
        name  = "PUBSUB_SUBSCRIPTION_ID"
        value = google_pubsub_subscription.events_sub.name
      }
      env {
        name  = "WORKLOAD_BACKEND"
        value = "simulator"
      }
      env {
        name  = "USE_MOCK_CLOUD_SERVICES"
        value = "false"
      }
    }
  }

  depends_on = [google_project_service.apis, google_service_account.scheduler_sa]
}

# Allow unauthenticated access for web dashboard
resource "google_cloud_run_service_iam_member" "public_access" {
  location = google_cloud_run_v2_service.scheduler_service.location
  project  = google_cloud_run_v2_service.scheduler_service.project
  service  = google_cloud_run_v2_service.scheduler_service.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}
