import { Helmet } from 'react-helmet-async';

interface SEOProps {
  title?: string;
  description?: string;
  canonical?: string;
  noIndex?: boolean;
  ogImage?: string;
  ogType?: 'website' | 'article' | 'product';
  jsonLd?: Record<string, unknown> | Record<string, unknown>[];
  keywords?: string;
}

const SITE_NAME = 'GlowUp';
const SITE_URL = 'https://glowup.app';
const DEFAULT_OG_IMAGE = '/opengraph.jpg';
const DISCLAIMER = ' AI-estimated guidance — not a medical diagnosis.';

export default function SEO({
  title,
  description,
  canonical,
  noIndex = false,
  ogImage = DEFAULT_OG_IMAGE,
  ogType = 'website',
  jsonLd,
  keywords,
}: SEOProps) {
  const fullTitle = title
    ? `${title} | ${SITE_NAME}`
    : `${SITE_NAME} — AI Skincare Analysis & Personalized Routine Platform`;

  const fullDescription = description
    ? `${description}${DISCLAIMER}`
    : `GlowUp uses AI-powered skin analysis to understand your skin, find compatible products, and build personalized skincare routines.${DISCLAIMER}`;

  const canonicalUrl = canonical ? `${SITE_URL}${canonical}` : undefined;

  const jsonLdScripts = jsonLd
    ? Array.isArray(jsonLd)
      ? jsonLd
      : [jsonLd]
    : [];

  return (
    <Helmet>
      <title>{fullTitle}</title>
      <meta name="description" content={fullDescription} />
      {keywords && <meta name="keywords" content={keywords} />}
      {noIndex
        ? <meta name="robots" content="noindex, nofollow" />
        : <meta name="robots" content="index, follow, max-snippet:-1, max-image-preview:large" />
      }
      {canonicalUrl && <link rel="canonical" href={canonicalUrl} />}

      <meta property="og:title" content={fullTitle} />
      <meta property="og:description" content={fullDescription} />
      <meta property="og:type" content={ogType} />
      <meta property="og:image" content={`${SITE_URL}${ogImage}`} />
      <meta property="og:image:alt" content={`${SITE_NAME} — ${title ?? 'AI Skincare Platform'}`} />
      {canonicalUrl && <meta property="og:url" content={canonicalUrl} />}
      <meta property="og:site_name" content={SITE_NAME} />

      <meta name="twitter:card" content="summary_large_image" />
      <meta name="twitter:title" content={fullTitle} />
      <meta name="twitter:description" content={fullDescription} />
      <meta name="twitter:image" content={`${SITE_URL}${ogImage}`} />

      {jsonLdScripts.map((schema, i) => (
        <script key={i} type="application/ld+json">
          {JSON.stringify(schema)}
        </script>
      ))}
    </Helmet>
  );
}
