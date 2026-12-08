/**
 * Infrastructure utility functions for context key generation
 */

/**
 * Builds a context stats key for use in contextStats mapping.
 * This key is used consistently across the application to identify
 * infrastructure contexts (Kubernetes, SSH Node Pools, Slurm clusters).
 *
 * @param {string} contextName - The context name (e.g., 'my-context', 'ssh-pool1', 'slurm-cluster')
 * @param {Object} options - Options for determining the context type
 * @param {boolean} [options.isSSH] - Whether this is an SSH Node Pool context
 * @param {boolean} [options.isSlurm] - Whether this is a Slurm cluster context
 * @param {string} [options.cloud] - Cloud type ('Kubernetes', 'SSH', 'slurm', or 'Slurm')
 * @returns {string} - The context stats key (e.g., 'kubernetes/my-context', 'ssh/pool1', 'slurm/cluster')
 */
export function buildContextStatsKey(contextName, options = {}) {
  if (!contextName) {
    return null;
  }

  const { isSSH, isSlurm, cloud } = options;

  // Determine context type from options or infer from context name
  let contextType = null;
  if (isSSH || cloud === 'SSH') {
    contextType = 'ssh';
  } else if (isSlurm || cloud?.toLowerCase() === 'slurm') {
    contextType = 'slurm';
  } else if (cloud === 'Kubernetes') {
    contextType = 'kubernetes';
  } else if (contextName.startsWith('ssh-')) {
    // Infer from context name if no explicit type provided
    contextType = 'ssh';
  } else {
    // Default to Kubernetes for backward compatibility
    contextType = 'kubernetes';
  }

  // Process context name based on type
  let processedName = contextName;
  if (contextType === 'ssh') {
    // Remove 'ssh-' prefix if present
    processedName = contextName.replace(/^ssh-/, '');
  }

  return `${contextType}/${processedName}`;
}

/**
 * Builds a context stats key from a cloud/region pair (used in jobs and clusters).
 * This is a convenience wrapper around buildContextStatsKey for the common
 * pattern where we have a cloud type and region/context name.
 *
 * @param {string} cloud - Cloud type ('Kubernetes', 'SSH', 'slurm', or 'Slurm')
 * @param {string} region - Region/context name (may include 'ssh-' prefix for SSH)
 * @returns {string|null} - The context stats key or null if invalid
 */
export function buildContextStatsKeyFromCloud(cloud, region) {
  if (!cloud || !region) {
    return null;
  }
  return buildContextStatsKey(region, { cloud });
}

/**
 * The text shown for a region that has a display name: a Kubernetes context
 * with `kubernetes.context_configs.<context>.display_name` on the API server,
 * which sends the name along with the cluster and managed job records.
 *
 * Mirrors `InfraInfo.formatted_str()` on the CLI: the display name stands in
 * for the context name, unless another context has the same display name, in
 * which case both are shown to tell them apart. The full text always has both.
 *
 * Display only: filters, sorting and links keep using the context name.
 *
 * @param {string} region - The region, i.e. the context name
 * @param {string} [displayName] - `region_display_name` of the record
 * @param {boolean} [ambiguous] - `region_display_name_ambiguous` of the record
 * @returns {{short: string, full: string}|null} - null without a display name
 *   (none configured, or an API server that does not send it)
 */
export function regionDisplayLabels(region, displayName, ambiguous) {
  if (!region || !displayName) {
    return null;
  }
  const full = `${displayName}, ${region}`;
  return { short: ambiguous ? full : displayName, full };
}
