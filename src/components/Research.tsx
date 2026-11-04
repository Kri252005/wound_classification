const metrics = [
  ['84.09%', 'Accuracy'],
  ['0.96', 'ROC-AUC'],
  ['0.89%', 'Precision'],
  ['0.82%', 'Recall'],
]

function Research() {
  return (
    <section className="research" id="research">
      <div className="section-head">
        <div>
          <p className="eyebrow"><i /> RESEARCH PERFORMANCE</p>

          <h2>
            Measured, not <em>marketed.</em>
          </h2>
        </div>

        <span className="analysis-id">
          
        </span>
      </div>

      <div className="metrics">
        {metrics.map(([value, label]) => (
          <div key={label}>
            <strong>{value}</strong>
            <small>{label}</small>
          </div>
        ))}
      </div>
    </section>
  )
}

export default Research
