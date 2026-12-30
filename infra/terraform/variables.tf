variable "aws_region" {
  description = "AWS region for the ECR repository"
  type        = string
  default     = "us-east-1"
}

variable "repo_name" {
  description = "ECR repository name"
  type        = string
  default     = "llm-api"
}

variable "image_retention_count" {
  description = "Number of tagged images to retain before expiring older ones"
  type        = number
  default     = 10
}

variable "github_repo" {
  description = "GitHub repository in owner/name format — scopes the OIDC trust to main-branch pushes (e.g. myorg/llm-api)"
  type        = string
}

variable "s3_bucket" {
  description = "S3 bucket name used to store models — grants the GitHub Actions role read access"
  type        = string
  default     = "aipet-jwn"
}

variable "vps_ip" {
  description = "Public IP of the cluster's tunnel, used for the llm-api and temporal DNS records. Has no default, so an old address can't be used by mistake"
  type        = string

  validation {
    condition     = can(cidrnetmask("${var.vps_ip}/32"))
    error_message = "vps_ip must be the tunnel's IPv4 address. Use make tf-plan or make tf-apply, which read it from the cluster."
  }
}
