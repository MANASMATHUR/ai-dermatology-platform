/** @type {import('next').NextConfig} */
const nextConfig = {
  experimental: {
    typedRoutes: false,
  },
  images: {
    domains: ['localhost', 'api.dermatology.ai', 'storage.googleapis.com'],
  },
}

module.exports = nextConfig
