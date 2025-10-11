from django.core.management.base import BaseCommand
from fuel_stations.models import FuelStation
import csv
import os

class Command(BaseCommand):
    help = 'Load fuel stations data from CSV'

    def handle(self, *args, **options):
        # Clear existing data
        FuelStation.objects.all().delete()

        csv_file = os.path.join('fuel_stations', 'fuel-prices-cleaned.csv')
        
        try:
            with open(csv_file, 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    # Dynamically join address fields if multiple exist
                    # Adjust these keys based on your CSV
                    address_parts = [
                        row.get('Address', ''),
                        row.get('City', ''),
                        row.get('State', ''),
                        row.get('Zip', '')
                    ]
                    full_address = ', '.join([part for part in address_parts if part])

                    FuelStation.objects.create(
                        truckstop_name=row.get('Truckstop Name', 'Unknown'),
                        address=full_address,
                        retail_price=float(row.get('Retail Price', 0)),
                        latitude=float(row.get('Latitude', 0)),
                        longitude=float(row.get('Longitude', 0))
                    )
            
            self.stdout.write(self.style.SUCCESS('Successfully loaded fuel stations data'))
            
        except Exception as e:
            self.stdout.write(self.style.ERROR(f'Error loading data: {str(e)}'))
