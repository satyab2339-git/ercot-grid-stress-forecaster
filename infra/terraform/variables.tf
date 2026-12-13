variable "region" {
  type    = string
  default = "us-east-2"
}

variable "env" {
  type    = string
  default = "prod"
}

variable "bucket_suffix" {
  type        = string
  description = "Random suffix to make the bucket name globally unique"
}

variable "image_tag" {
  type    = string
  default = "latest"
}

variable "subnet_ids" {
  type        = list(string)
  description = "Subnets for the Fargate task"
}

variable "monthly_budget_usd" {
  type    = string
  default = "20"
}

variable "budget_emails" {
  type    = list(string)
  default = []
}
