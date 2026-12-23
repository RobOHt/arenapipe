variable "project_name" {
  description = "Short identifier used as prefix for all ArenaPipe infrastructure resources."
  type        = string
  default     = "arenapipe"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,24}$", var.project_name))
    error_message = "project_name must be lowercase alphanumeric/hyphens and 3-25 characters long."
  }
}

variable "environment" {
  description = "Deployment environment (dev, staging, prod)."
  type        = string
  default     = "prod"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of dev, staging, or prod."
  }
}

variable "aws_region" {
  description = "Primary AWS region closest to the arena fiber handoff."
  type        = string
  default     = "us-east-1"
}

variable "venue_id" {
  description = "Arena venue identifier (e.g. qsla-toronto, summer-league-vegas)."
  type        = string
  default     = "qsla-toronto"
}

variable "vpc_id" {
  description = "VPC ID hosting the ArenaPipe EKS cluster and private GPU subnets."
  type        = string
}

variable "private_subnet_ids" {
  description = "Private subnet IDs across at least two AZs for EKS GPU node groups."
  type        = list(string)

  validation {
    condition     = length(var.private_subnet_ids) >= 2
    error_message = "Provide at least two private subnets for multi-AZ broadcast failover."
  }
}

variable "eks_cluster_version" {
  description = "Kubernetes version for the ArenaPipe EKS control plane."
  type        = string
  default     = "1.31"
}

variable "spot_gpu_instance_types" {
  description = "Diversified Spot GPU instance fleet for parallel 3D/4D segment reconstruction burst."
  type        = list(string)
  default     = ["g6e.12xlarge", "g6e.4xlarge", "p5.48xlarge"]
}

variable "spot_gpu_min_size" {
  description = "Minimum Spot GPU worker nodes (scales to 0 off-game)."
  type        = number
  default     = 0
}

variable "spot_gpu_desired_size" {
  description = "Desired Spot GPU worker nodes during active game windows."
  type        = number
  default     = 4
}

variable "spot_gpu_max_size" {
  description = "Maximum Spot GPU burst pool capacity."
  type        = number
  default     = 24
}

variable "standby_gpu_instance_types" {
  description = "On-Demand GPU instance types reserved as warm standby for live broadcast failover."
  type        = list(string)
  default     = ["g6e.12xlarge", "p5.48xlarge"]
}

variable "standby_gpu_min_size" {
  description = "Minimum warm On-Demand standby GPU nodes protecting the 20s broadcast SLA."
  type        = number
  default     = 2
}

variable "standby_gpu_desired_size" {
  description = "Desired warm On-Demand standby GPU nodes."
  type        = number
  default     = 2
}

variable "standby_gpu_max_size" {
  description = "Maximum On-Demand standby GPU nodes during Spot preemption surges."
  type        = number
  default     = 6
}

variable "raw_capture_retention_days" {
  description = "Number of days before raw 36-camera ingest shards expire from S3."
  type        = number
  default     = 30

  validation {
    condition     = var.raw_capture_retention_days >= 1 && var.raw_capture_retention_days <= 365
    error_message = "raw_capture_retention_days must be between 1 and 365."
  }
}

variable "cloudflare_account_id" {
  description = "Cloudflare account ID owning the zero-egress R2 spatial chunk bucket (inject via TF_VAR)."
  type        = string
}

variable "cloudflare_zone_id" {
  description = "Cloudflare DNS zone ID serving immutable ARNP volumetric replay chunks (inject via TF_VAR)."
  type        = string
}

variable "cdn_hostname" {
  description = "Public CDN hostname backed by Cloudflare R2 for viral spatial replay streaming."
  type        = string
  default     = "replays.arenapipe.example.com"
}

variable "broadcast_turnaround_sla_seconds" {
  description = "Maximum allowable p99 end-to-end live replay turnaround before paging on-call."
  type        = number
  default     = 20
}

variable "spot_preemption_alarm_threshold" {
  description = "Spot interruption count within 5 minutes that triggers standby failover alert."
  type        = number
  default     = 3
}

variable "alert_sns_topic_arn" {
  description = "Optional SNS topic ARN for CloudWatch SLA and preemption alarms."
  type        = string
  default     = ""
}

variable "common_tags" {
  description = "Additional tags applied across all AWS resources."
  type        = map(string)
  default     = {}
}
