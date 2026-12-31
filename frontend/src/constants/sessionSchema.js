/**
 * Input schema metadata for all 17 features of the UCI Online Shoppers
 * Purchasing Intention Dataset (ID: 468).
 *
 * Notice: NO invented default customer data is pre-filled in the form.
 * The two optional sample loaders contain VERIFIED raw rows extracted directly
 * from `dataset/online_shoppers_intention.csv`.
 */

export const MONTH_OPTIONS = [
  'Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec',
]

export const VISITOR_TYPE_OPTIONS = [
  { value: 'New_Visitor', label: 'New Visitor' },
  { value: 'Returning_Visitor', label: 'Returning Visitor' },
  { value: 'Other', label: 'Other' },
]

export const OS_OPTIONS = Array.from({ length: 8 }, (_, i) => String(i + 1))
export const BROWSER_OPTIONS = Array.from({ length: 13 }, (_, i) => String(i + 1))
export const REGION_OPTIONS = Array.from({ length: 9 }, (_, i) => String(i + 1))
export const TRAFFIC_TYPE_OPTIONS = Array.from({ length: 20 }, (_, i) => String(i + 1))

export const EMPTY_FORM_VALUES = {
  Administrative: '',
  Administrative_Duration: '',
  Informational: '',
  Informational_Duration: '',
  ProductRelated: '',
  ProductRelated_Duration: '',
  BounceRates: '',
  ExitRates: '',
  PageValues: '',
  SpecialDay: '',
  Month: '',
  OperatingSystems: '',
  Browser: '',
  Region: '',
  TrafficType: '',
  VisitorType: '',
  Weekend: '',
}

export const FORM_GROUPS = [
  {
    title: 'Page Activity & Duration',
    description: 'Counts and total time spent (seconds) across site sections.',
    fields: [
      {
        name: 'Administrative',
        label: 'Administrative Pages',
        type: 'int',
        min: 0,
        step: 1,
        placeholder: 'e.g. 0',
        help: 'Non-negative integer count of account/admin pages visited.',
      },
      {
        name: 'Administrative_Duration',
        label: 'Administrative Duration (s)',
        type: 'float',
        min: 0,
        step: 'any',
        placeholder: 'e.g. 0.0',
        help: 'Total time spent on administrative pages in seconds.',
      },
      {
        name: 'Informational',
        label: 'Informational Pages',
        type: 'int',
        min: 0,
        step: 1,
        placeholder: 'e.g. 0',
        help: 'Non-negative integer count of help/policy/info pages visited.',
      },
      {
        name: 'Informational_Duration',
        label: 'Informational Duration (s)',
        type: 'float',
        min: 0,
        step: 'any',
        placeholder: 'e.g. 0.0',
        help: 'Total time spent on informational pages in seconds.',
      },
      {
        name: 'ProductRelated',
        label: 'Product-Related Pages',
        type: 'int',
        min: 0,
        step: 1,
        placeholder: 'e.g. 1',
        help: 'Non-negative integer count of product pages viewed.',
      },
      {
        name: 'ProductRelated_Duration',
        label: 'Product-Related Duration (s)',
        type: 'float',
        min: 0,
        step: 'any',
        placeholder: 'e.g. 0.0',
        help: 'Total time spent browsing product-related pages in seconds.',
      },
    ],
  },
  {
    title: 'Behavioral & Value Metrics',
    description: 'Google Analytics session engagement and historical page value metrics.',
    fields: [
      {
        name: 'BounceRates',
        label: 'Bounce Rate',
        type: 'float',
        min: 0,
        max: 1,
        step: 'any',
        placeholder: '0.0 to 1.0',
        help: 'Average bounce rate of visited pages (UCI dataset spans 0.0–0.2).',
      },
      {
        name: 'ExitRates',
        label: 'Exit Rate',
        type: 'float',
        min: 0,
        max: 1,
        step: 'any',
        placeholder: '0.0 to 1.0',
        help: 'Average exit rate of visited pages (UCI dataset spans 0.0–0.2).',
      },
      {
        name: 'PageValues',
        label: 'Page Values',
        type: 'float',
        min: 0,
        step: 'any',
        placeholder: 'e.g. 0.0',
        help: 'Average historical value of pages visited prior to completing a transaction.',
      },
      {
        name: 'SpecialDay',
        label: 'Special Day Proximity',
        type: 'float',
        min: 0,
        max: 1,
        step: 'any',
        placeholder: '0.0 to 1.0',
        help: 'Closeness to a holiday (0.0 = not near, 1.0 = exact special day).',
      },
    ],
  },
  {
    title: 'Session Context & Categorical Identifiers',
    description: 'Temporal, visitor, and technical identifiers treated categorically during modeling.',
    fields: [
      {
        name: 'Month',
        label: 'Month',
        type: 'select',
        options: MONTH_OPTIONS.map((m) => ({ value: m, label: m })),
        help: 'Month of the year (Jan and Apr are not present in the original UCI dataset).',
      },
      {
        name: 'VisitorType',
        label: 'Visitor Type',
        type: 'select',
        options: VISITOR_TYPE_OPTIONS,
        help: 'Whether the session belongs to a new, returning, or other visitor.',
      },
      {
        name: 'Weekend',
        label: 'Weekend Session',
        type: 'boolean',
        options: [
          { value: 'false', label: 'No (Weekday)' },
          { value: 'true', label: 'Yes (Weekend)' },
        ],
        help: 'True if the session occurred on Saturday or Sunday.',
      },
      {
        name: 'OperatingSystems',
        label: 'Operating System Code',
        type: 'select',
        options: OS_OPTIONS.map((v) => ({ value: v, label: `OS ${v}` })),
        help: 'Integer-coded operating system identifier (1–8).',
      },
      {
        name: 'Browser',
        label: 'Browser Code',
        type: 'select',
        options: BROWSER_OPTIONS.map((v) => ({ value: v, label: `Browser ${v}` })),
        help: 'Integer-coded browser identifier (1–13).',
      },
      {
        name: 'Region',
        label: 'Region Code',
        type: 'select',
        options: REGION_OPTIONS.map((v) => ({ value: v, label: `Region ${v}` })),
        help: 'Integer-coded geographic region identifier (1–9).',
      },
      {
        name: 'TrafficType',
        label: 'Traffic Type Code',
        type: 'select',
        options: TRAFFIC_TYPE_OPTIONS.map((v) => ({
          value: v,
          label: v === '12' ? 'Traffic 12 (unseen in train)' : `Traffic ${v}`,
        })),
        help: 'Integer-coded traffic source identifier (1–20; code 12 is handled as unseen).',
      },
    ],
  },
]

/**
 * Verified raw rows directly from dataset/online_shoppers_intention.csv
 * (NOT synthetic/invented defaults).
 */
export const VERIFIED_DATASET_SAMPLES = {
  purchase: {
    label: 'Dataset Row #5464 (Actual Purchase)',
    actualOutcome: 'Revenue=True',
    values: {
      Administrative: '3',
      Administrative_Duration: '89.6',
      Informational: '0',
      Informational_Duration: '0',
      ProductRelated: '57',
      ProductRelated_Duration: '1721.906667',
      BounceRates: '0',
      ExitRates: '0.005932203',
      PageValues: '204.0079491',
      SpecialDay: '0',
      Month: 'Nov',
      OperatingSystems: '2',
      Browser: '2',
      Region: '1',
      TrafficType: '4',
      VisitorType: 'Returning_Visitor',
      Weekend: 'true',
    },
  },
  nonPurchase: {
    label: 'Dataset Row #0 (Actual Non-Purchase)',
    actualOutcome: 'Revenue=False',
    values: {
      Administrative: '0',
      Administrative_Duration: '0',
      Informational: '0',
      Informational_Duration: '0',
      ProductRelated: '1',
      ProductRelated_Duration: '0',
      BounceRates: '0.2',
      ExitRates: '0.2',
      PageValues: '0',
      SpecialDay: '0',
      Month: 'Feb',
      OperatingSystems: '1',
      Browser: '1',
      Region: '1',
      TrafficType: '1',
      VisitorType: 'Returning_Visitor',
      Weekend: 'false',
    },
  },
}

/**
 * Validate raw form strings on the client and produce a clean API payload.
 * Returns { errors, payload }.
 */
export function validateAndBuildPayload(values) {
  const errors = {}
  const payload = {}

  for (const group of FORM_GROUPS) {
    for (const field of group.fields) {
      const raw = values[field.name]
      const str = typeof raw === 'string' ? raw.trim() : ''

      if (str === '') {
        errors[field.name] = 'This field is required.'
        continue
      }

      if (field.type === 'int') {
        const num = Number(str)
        if (!Number.isFinite(num) || !Number.isInteger(num) || num < 0) {
          errors[field.name] = 'Enter a non-negative whole number.'
        } else {
          payload[field.name] = num
        }
      } else if (field.type === 'float') {
        const num = Number(str)
        if (!Number.isFinite(num)) {
          errors[field.name] = 'Enter a valid finite number.'
        } else if (field.min !== undefined && num < field.min) {
          errors[field.name] = `Must be at least ${field.min}.`
        } else if (field.max !== undefined && num > field.max) {
          errors[field.name] = `Must be at most ${field.max}.`
        } else {
          payload[field.name] = num
        }
      } else if (field.type === 'boolean') {
        if (str !== 'true' && str !== 'false') {
          errors[field.name] = 'Select Yes or No.'
        } else {
          payload[field.name] = str === 'true'
        }
      } else if (['OperatingSystems', 'Browser', 'Region', 'TrafficType'].includes(field.name)) {
        const idNum = Number(str)
        if (!Number.isInteger(idNum) || idNum <= 0) {
          errors[field.name] = 'Select a valid identifier code.'
        } else {
          payload[field.name] = idNum
        }
      } else {
        payload[field.name] = str
      }
    }
  }

  return { errors, payload }
}

/**
 * Brief human-readable interpretations of common model features (association only,
 * never causal claims).
 */
export const FEATURE_INTERPRETATIONS = {
  PageValues: 'Average historical value of pages visited prior to a transaction. High values strongly associate with purchase intent in the model.',
  ExitRates: 'Share of visits exiting from a given page. Lower exit rates indicate deeper browsing flow and correlate with higher predicted conversion.',
  Administrative: 'Count of account, login, or checkout-adjacent administrative pages visited during the session.',
  Administrative_Duration: 'Time spent on administrative pages (e.g., account or order-prep pages).',
  ProductRelated: 'Total number of product pages viewed; more product exploration is associated with higher intent.',
  ProductRelated_Duration: 'Cumulative seconds spent viewing product pages.',
  BounceRates: 'Rate of single-page visits with no interaction. High bounce rates strongly associate with non-purchase sessions.',
  Informational: 'Count of informational pages (e.g., policies, FAQs, contact pages) visited.',
  Month_Nov: 'Indicator for November sessions, when the dataset shows its peak holiday-season conversion rate.',
  Month_May: 'Indicator for May sessions, the highest-volume month in the dataset.',
  Month_Mar: 'Indicator for March sessions, reflecting lower spring conversion rates in the dataset.',
  Month_Sep: 'Indicator for September sessions.',
  TrafficType_2: 'Indicator for traffic source code 2, one of the highest-volume and strongest-converting channels in the dataset.',
  TrafficType_3: 'Indicator for traffic source code 3.',
  TrafficType_1: 'Indicator for traffic source code 1.',
  Region_1: 'Indicator for geographic region code 1 (largest regional segment in the dataset).',
  Region_3: 'Indicator for geographic region code 3.',
  Region_4: 'Indicator for geographic region code 4.',
  OperatingSystems_2: 'Indicator for operating system code 2 (most common OS in the dataset).',
  VisitorType_New_Visitor: 'Indicator for first-time visitors, who convert at a higher rate than returning visitors in this dataset.',
  VisitorType_Returning_Visitor: 'Indicator for returning visitors, who represent the majority of total session traffic.',
}
