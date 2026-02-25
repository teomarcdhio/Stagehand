FROM mcr.microsoft.com/playwright:v1.50.0-jammy

# Set working directory
WORKDIR /app

# Copy package files
COPY package.json ./

# Install dependencies (browsers are already installed in base image, but we need node modules)
RUN npm install

# Copy source code
COPY . .

# Command to run the script
CMD ["npm", "start"]
