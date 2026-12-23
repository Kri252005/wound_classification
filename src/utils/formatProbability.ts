export function formatProbability(probability: number): string {
  const percentage = probability * 100

  // Report very high outputs as a lower bound, including saturated softmax outputs.
  if (percentage >= 99.99) {
    return '≥99.99%'
  }

  return `${percentage.toFixed(2)}%`
}
