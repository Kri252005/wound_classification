const steps = [
  [
    '01',
    'Image input',
    'Wound image is uploaded through the WoundScope interface.',
  ],
  [
    '02',
    'Preprocessing',
    'Image is resized to 224 × 224 pixels and prepared for model input.',
  ],
  [
    '03',
    'Feature extraction',
    'DenseNet169 extracts important visual features from the image.',
  ],
  [
    '04',
    'Model inference',
    'The trained model classifies the image into six wound categories.',
  ],
  [
    '05',
    'Confidence report',
    'The predicted wound class and confidence score are displayed in the UI.',
  ],
]

function Methodology() {
  return (
    <section className="method" id="method">
      <div>
        <p className="eyebrow"><i /> METHODOLOGY</p>

        <h2>
          Built around a
          <br />
          <em>disciplined</em> pipeline.
        </h2>
      </div>

      <div className="pipeline">
        {steps.map(([number, title, description]) => (
          <article key={number}>
            <span>{number}</span>

            <div>
              <h3>{title}</h3>
              <p>{description}</p>
            </div>
          </article>
        ))}
      </div>
    </section>
  )
}

export default Methodology
