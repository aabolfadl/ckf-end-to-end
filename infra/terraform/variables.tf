variable "dex_username" {
  description = "Static Dex user; you type it into the \"Email Address\" field at login."
  type        = string
  default     = "admin"
}

variable "dex_password" {
  description = "Password of the static Dex user. Pass it as TF_VAR_dex_password, never in a file."
  type        = string
  sensitive   = true

  validation {
    condition     = length(var.dex_password) >= 12
    error_message = "Use at least 12 characters: the dashboard is reachable from your laptop."
  }
}
