output "raw_capture_bucket_name" {
  description = "Name of the S3 bucket storing raw 36-camera arena capture shards."
  value       = aws_s3_bucket.raw_arena_capture.bucket
}

output "raw_capture_bucket_arn" {
  description = "ARN of the S3 raw arena capture bucket."
  value       = aws_s3_bucket.raw_arena_capture.arn
}

output "eks_cluster_name" {
  description = "Name of the ArenaPipe EKS cluster."
  value       = aws_eks_cluster.arenapipe.name
}

output "eks_cluster_endpoint" {
  description = "Private Kubernetes API endpoint of the ArenaPipe EKS cluster."
  value       = aws_eks_cluster.arenapipe.endpoint
}

output "gpu_spot_burst_node_group_arn" {
  description = "ARN of the Spot g6e/p5 GPU burst node group."
  value       = aws_eks_node_group.gpu_spot_burst.arn
}

output "gpu_ondemand_standby_node_group_arn" {
  description = "ARN of the On-Demand warm standby GPU node group for live broadcast failover."
  value       = aws_eks_node_group.gpu_ondemand_standby.arn
}

output "live_replay_queue_url" {
  description = "SQS FIFO URL used to dispatch live replay jobs to KEDA-scaled GPU workers."
  value       = aws_sqs_queue.live_replay_dispatch.url
}

output "live_replay_queue_arn" {
  description = "ARN of the SQS FIFO live-replay dispatch queue."
  value       = aws_sqs_queue.live_replay_dispatch.arn
}

output "live_replay_dlq_arn" {
  description = "ARN of the SQS FIFO Dead-Letter Queue for failed replay jobs."
  value       = aws_sqs_queue.live_replay_dlq.arn
}

output "r2_published_chunks_bucket_name" {
  description = "Cloudflare R2 zero-egress bucket serving published ARNP volumetric replay chunks."
  value       = cloudflare_r2_bucket.published_spatial_chunks.name
}

output "cloudwatch_sla_alarm_arns" {
  description = "ARNs of CloudWatch alarms enforcing the 20s broadcast SLA and Spot preemption detection."
  value = {
    broadcast_turnaround_sla = aws_cloudwatch_metric_alarm.broadcast_turnaround_sla.arn
    spot_preemption_surge    = aws_cloudwatch_metric_alarm.spot_preemption_surge.arn
    live_replay_dlq_depth    = aws_cloudwatch_metric_alarm.live_replay_dlq_depth.arn
  }
}
