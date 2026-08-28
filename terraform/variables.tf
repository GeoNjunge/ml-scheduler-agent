variable "project_id" {
  description = "The Google Cloud Project ID"
  type        = string
  default     = "ml-scheduler-demo-project"
}

variable "region" {
  description = "The Google Cloud Region for Cloud Run, Workflows, and Artifact Registry"
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "The Google Cloud Zone for Compute Engine VM instances"
  type        = string
  default     = "us-central1-a"
}

variable "service_name" {
  description = "Name of the Cloud Run service"
  type        = string
  default     = "ml-scheduler-service"
}

variable "container_image" {
  description = "Container image URI for Cloud Run"
  type        = string
  default     = "gcr.io/ml-scheduler-demo-project/ml-scheduler-service:latest"
}

variable "pubsub_topic_name" {
  description = "Cloud Pub/Sub topic name for workload events"
  type        = string
  default     = "ml-scheduler-events"
}

variable "workflow_name" {
  description = "Name of the Google Cloud Workflow"
  type        = string
  default     = "multi-step-reschedule"
}
