output "service_url" {
  description = "The primary URL of the deployed Cloud Run service"
  value       = google_cloud_run_v2_service.scheduler_service.uri
}

output "service_account_email" {
  description = "The email of the runtime service account"
  value       = google_service_account.scheduler_sa.email
}

output "pubsub_topic_id" {
  description = "The ID of the Cloud Pub/Sub topic"
  value       = google_pubsub_topic.events_topic.id
}

output "workflow_id" {
  description = "The ID of the deployed Cloud Workflow"
  value       = google_workflows_workflow.reschedule_workflow.id
}
