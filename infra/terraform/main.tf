terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.75"
    }
    cloudflare = {
      source  = "cloudflare/cloudflare"
      version = "~> 4.45"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

# Authenticates exclusively via CLOUDFLARE_API_TOKEN environment variable (no hardcoded secrets).
provider "cloudflare" {}

locals {
  name_prefix   = "${var.project_name}-${var.environment}-${var.venue_id}"
  alarm_actions = var.alert_sns_topic_arn != "" ? [var.alert_sns_topic_arn] : []
  merged_tags = merge(
    {
      Project     = var.project_name
      Environment = var.environment
      Venue       = var.venue_id
      ManagedBy   = "terraform"
      Workload    = "live-volumetric-replay"
    },
    var.common_tags,
  )
}

# =============================================================================
# 1. AWS S3 Raw 36-Camera Arena Capture Bucket (Intelligent-Tiering + Expiry)
# =============================================================================

resource "aws_s3_bucket" "raw_arena_capture" {
  bucket        = "${local.name_prefix}-raw-capture"
  force_destroy = var.environment != "prod"
  tags          = local.merged_tags
}

resource "aws_s3_bucket_public_access_block" "raw_arena_capture" {
  bucket = aws_s3_bucket.raw_arena_capture.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "raw_arena_capture" {
  bucket = aws_s3_bucket.raw_arena_capture.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "raw_arena_capture" {
  bucket = aws_s3_bucket.raw_arena_capture.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_intelligent_tiering_configuration" "raw_arena_capture" {
  bucket = aws_s3_bucket.raw_arena_capture.id
  name   = "multiview-shards-auto-tiering"
  status = "Enabled"

  filter {
    prefix = "shards/"
  }

  tiering {
    access_tier = "ARCHIVE_ACCESS"
    days        = 90
  }

  tiering {
    access_tier = "DEEP_ARCHIVE_ACCESS"
    days        = 180
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "raw_arena_capture" {
  bucket = aws_s3_bucket.raw_arena_capture.id

  rule {
    id     = "raw-ingest-tiering-and-expiry"
    status = "Enabled"

    filter {
      prefix = "raw/"
    }

    transition {
      days          = 0
      storage_class = "INTELLIGENT_TIERING"
    }

    expiration {
      days = var.raw_capture_retention_days
    }

    noncurrent_version_expiration {
      noncurrent_days = 7
    }

    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }

  rule {
    id     = "training-shards-intelligent-tiering"
    status = "Enabled"

    filter {
      prefix = "shards/"
    }

    transition {
      days          = 0
      storage_class = "INTELLIGENT_TIERING"
    }

    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }
}

# =============================================================================
# 2. AWS EKS Cluster + Hybrid GPU Node Groups (Spot Burst + On-Demand Standby)
# =============================================================================

resource "aws_iam_role" "eks_cluster" {
  name = "${local.name_prefix}-eks-cluster-role"
  tags = local.merged_tags

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Principal = {
          Service = "eks.amazonaws.com"
        }
        Action = "sts:AssumeRole"
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "eks_cluster_policy" {
  role       = aws_iam_role.eks_cluster.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKSClusterPolicy"
}

resource "aws_iam_role" "eks_gpu_nodes" {
  name = "${local.name_prefix}-eks-gpu-node-role"
  tags = local.merged_tags

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Principal = {
          Service = "ec2.amazonaws.com"
        }
        Action = "sts:AssumeRole"
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "eks_worker_node_policy" {
  role       = aws_iam_role.eks_gpu_nodes.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKSWorkerNodePolicy"
}

resource "aws_iam_role_policy_attachment" "eks_cni_policy" {
  role       = aws_iam_role.eks_gpu_nodes.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKS_CNI_Policy"
}

resource "aws_iam_role_policy_attachment" "eks_ecr_readonly" {
  role       = aws_iam_role.eks_gpu_nodes.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"
}

resource "aws_security_group" "eks_gpu_workers" {
  name_prefix = "${local.name_prefix}-eks-gpu-"
  description = "Security group for ArenaPipe EKS GPU replay workers (NCCL intra-cluster + HTTPS egress)"
  vpc_id      = var.vpc_id
  tags        = local.merged_tags

  ingress {
    description = "Allow intra-cluster NCCL/DDP multi-GPU communication and K8s control plane"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    self        = true
  }

  egress {
    description = "Allow HTTPS egress to S3, SQS, ECR, and Cloudflare R2"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_eks_cluster" "arenapipe" {
  name     = "${local.name_prefix}-eks"
  version  = var.eks_cluster_version
  role_arn = aws_iam_role.eks_cluster.arn
  tags     = local.merged_tags

  vpc_config {
    subnet_ids              = var.private_subnet_ids
    security_group_ids      = [aws_security_group.eks_gpu_workers.id]
    endpoint_private_access = true
    endpoint_public_access  = false
  }

  depends_on = [aws_iam_role_policy_attachment.eks_cluster_policy]
}

resource "aws_launch_template" "gpu_spot_burst" {
  name_prefix = "${local.name_prefix}-gpu-spot-"
  tags        = local.merged_tags

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
  }

  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size           = 250
      volume_type           = "gp3"
      iops                  = 6000
      throughput            = 500
      encrypted             = true
      delete_on_termination = true
    }
  }
}

resource "aws_launch_template" "gpu_ondemand_standby" {
  name_prefix = "${local.name_prefix}-gpu-standby-"
  tags        = local.merged_tags

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
  }

  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size           = 250
      volume_type           = "gp3"
      iops                  = 6000
      throughput            = 500
      encrypted             = true
      delete_on_termination = true
    }
  }
}

# Cost-optimized Spot g6e/p5 burst pool for parallel 8-way Indexed segment jobs
resource "aws_eks_node_group" "gpu_spot_burst" {
  cluster_name    = aws_eks_cluster.arenapipe.name
  node_group_name = "${local.name_prefix}-gpu-spot-burst"
  node_role_arn   = aws_iam_role.eks_gpu_nodes.arn
  subnet_ids      = var.private_subnet_ids
  capacity_type   = "SPOT"
  ami_type        = "AL2023_x86_64_NVIDIA"
  instance_types  = var.spot_gpu_instance_types
  tags            = local.merged_tags

  launch_template {
    id      = aws_launch_template.gpu_spot_burst.id
    version = aws_launch_template.gpu_spot_burst.latest_version
  }

  scaling_config {
    min_size     = var.spot_gpu_min_size
    desired_size = var.spot_gpu_desired_size
    max_size     = var.spot_gpu_max_size
  }

  labels = {
    "workload-pool"          = "spot-burst"
    "arenapipe.io/tier"      = "burst"
    "nvidia.com/gpu.present" = "true"
  }

  taint {
    key    = "nvidia.com/gpu"
    value  = "true"
    effect = "NO_SCHEDULE"
  }

  taint {
    key    = "arenapipe.io/spot"
    value  = "true"
    effect = "NO_SCHEDULE"
  }

  depends_on = [
    aws_iam_role_policy_attachment.eks_worker_node_policy,
    aws_iam_role_policy_attachment.eks_cni_policy,
    aws_iam_role_policy_attachment.eks_ecr_readonly,
  ]
}

# Dedicated On-Demand g6e/p5 warm standby pool for zero-cold-start live failover
resource "aws_eks_node_group" "gpu_ondemand_standby" {
  cluster_name    = aws_eks_cluster.arenapipe.name
  node_group_name = "${local.name_prefix}-gpu-ondemand-standby"
  node_role_arn   = aws_iam_role.eks_gpu_nodes.arn
  subnet_ids      = var.private_subnet_ids
  capacity_type   = "ON_DEMAND"
  ami_type        = "AL2023_x86_64_NVIDIA"
  instance_types  = var.standby_gpu_instance_types
  tags            = local.merged_tags

  launch_template {
    id      = aws_launch_template.gpu_ondemand_standby.id
    version = aws_launch_template.gpu_ondemand_standby.latest_version
  }

  scaling_config {
    min_size     = var.standby_gpu_min_size
    desired_size = var.standby_gpu_desired_size
    max_size     = var.standby_gpu_max_size
  }

  labels = {
    "workload-pool"          = "ondemand-standby"
    "arenapipe.io/tier"      = "broadcast-sla"
    "nvidia.com/gpu.present" = "true"
  }

  taint {
    key    = "nvidia.com/gpu"
    value  = "true"
    effect = "NO_SCHEDULE"
  }

  depends_on = [
    aws_iam_role_policy_attachment.eks_worker_node_policy,
    aws_iam_role_policy_attachment.eks_cni_policy,
    aws_iam_role_policy_attachment.eks_ecr_readonly,
  ]
}

# =============================================================================
# 3. AWS SQS FIFO Live-Replay Dispatch Queue + Dead-Letter Queue
# =============================================================================

resource "aws_sqs_queue" "live_replay_dlq" {
  name                        = "${local.name_prefix}-live-replay-dlq.fifo"
  fifo_queue                  = true
  content_based_deduplication = true
  sqs_managed_sse_enabled     = true
  message_retention_seconds   = 1209600 # 14 days for post-game forensic replay
  tags                        = local.merged_tags
}

resource "aws_sqs_queue" "live_replay_dispatch" {
  name                        = "${local.name_prefix}-live-replay-dispatch.fifo"
  fifo_queue                  = true
  content_based_deduplication = true
  deduplication_scope         = "messageGroup"
  fifo_throughput_limit       = "perMessageGroupId"
  visibility_timeout_seconds  = 30
  message_retention_seconds   = 3600
  receive_wait_time_seconds   = 5
  sqs_managed_sse_enabled     = true
  tags                        = local.merged_tags

  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.live_replay_dlq.arn
    maxReceiveCount     = 3
  })
}

# =============================================================================
# 4. Cloudflare R2 Spatial Chunk Bucket (Zero Egress) + Immutable CDN Rules
# =============================================================================

resource "cloudflare_r2_bucket" "published_spatial_chunks" {
  account_id = var.cloudflare_account_id
  name       = "${local.name_prefix}-spatial-chunks"
  location   = "ENAM"
}

resource "cloudflare_ruleset" "spatial_chunks_cdn_cache" {
  zone_id     = var.cloudflare_zone_id
  name        = "${local.name_prefix}-spatial-chunks-cache"
  description = "Immutable 1-year edge/browser cache for published ARNP volumetric replay chunks"
  kind        = "zone"
  phase       = "http_request_cache_settings"

  rules {
    action      = "set_cache_settings"
    description = "Cache immutable ARNP spatial chunks at Cloudflare edge with zero R2 egress"
    enabled     = true
    expression  = "(http.host eq \"${var.cdn_hostname}\" and (starts_with(http.request.uri.path, \"/replays/\") or ends_with(http.request.uri.path, \".arnp\")))"

    action_parameters {
      cache = true

      edge_ttl {
        mode    = "override_origin"
        default = 31536000
      }

      browser_ttl {
        mode    = "override_origin"
        default = 31536000
      }
    }
  }
}

resource "cloudflare_ruleset" "spatial_chunks_immutable_headers" {
  zone_id     = var.cloudflare_zone_id
  name        = "${local.name_prefix}-spatial-chunks-headers"
  description = "Enforce immutable Cache-Control headers for published ARNP chunks"
  kind        = "zone"
  phase       = "http_response_headers_transform"

  rules {
    action      = "rewrite"
    description = "Attach Cache-Control: public, max-age=31536000, immutable to replay chunks"
    enabled     = true
    expression  = "(http.host eq \"${var.cdn_hostname}\" and (starts_with(http.request.uri.path, \"/replays/\") or ends_with(http.request.uri.path, \".arnp\")))"

    action_parameters {
      headers {
        name      = "Cache-Control"
        operation = "set"
        value     = "public, max-age=31536000, immutable"
      }

      headers {
        name      = "Cross-Origin-Resource-Policy"
        operation = "set"
        value     = "cross-origin"
      }
    }
  }
}

# =============================================================================
# 5. CloudWatch SLA Latency & Spot Preemption Alarms
# =============================================================================

resource "aws_cloudwatch_metric_alarm" "broadcast_turnaround_sla" {
  alarm_name          = "${local.name_prefix}-broadcast-turnaround-sla-breach"
  alarm_description   = "Triggers when p99 live broadcast volumetric replay turnaround exceeds ${var.broadcast_turnaround_sla_seconds}s SLA."
  namespace           = "ArenaPipe/LiveReplay"
  metric_name         = "ReplayTurnaroundSeconds"
  extended_statistic  = "p99"
  period              = 60
  evaluation_periods  = 1
  datapoints_to_alarm = 1
  comparison_operator = "GreaterThanThreshold"
  threshold           = var.broadcast_turnaround_sla_seconds
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
  tags                = local.merged_tags

  dimensions = {
    VenueId     = var.venue_id
    Environment = var.environment
  }
}

resource "aws_cloudwatch_metric_alarm" "spot_preemption_surge" {
  alarm_name          = "${local.name_prefix}-spot-preemption-surge"
  alarm_description   = "Triggers when Spot GPU preemption surge exceeds threshold, signaling On-Demand standby failover."
  namespace           = "ArenaPipe/Compute"
  metric_name         = "SpotInterruptionCount"
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  datapoints_to_alarm = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  threshold           = var.spot_preemption_alarm_threshold
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
  tags                = local.merged_tags

  dimensions = {
    ClusterName = aws_eks_cluster.arenapipe.name
    NodePool    = "spot-burst"
  }
}

resource "aws_cloudwatch_metric_alarm" "live_replay_dlq_depth" {
  alarm_name          = "${local.name_prefix}-live-replay-dlq-nonzero"
  alarm_description   = "Triggers when failed live replay jobs land in the FIFO Dead-Letter Queue."
  namespace           = "AWS/SQS"
  metric_name         = "ApproximateNumberOfMessagesVisible"
  statistic           = "Maximum"
  period              = 60
  evaluation_periods  = 1
  comparison_operator = "GreaterThanThreshold"
  threshold           = 0
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
  tags                = local.merged_tags

  dimensions = {
    QueueName = aws_sqs_queue.live_replay_dlq.name
  }
}
