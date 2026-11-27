import unittest
from unittest.mock import patch
import httpx
from app.main import app


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url='http://test'
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_health(self):
        with patch('app.main.api_key', return_value=''):
            response = await self.client.get('/api/health')
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()['ai_connected'])

    async def test_point_solution(self):
        response = await self.client.post('/api/solve/point', json={'x':40,'y':30,'z':50})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result['point'], {'x':40,'y':30,'z':50})
        self.assertEqual(len(result['steps']), 4)
        self.assertIn('50', result['steps'][2]['explanation'])

    async def test_invalid_coordinates(self):
        for value in [-1, 101, 'invalid']:
            response = await self.client.post('/api/solve/point', json={'x':value})
            self.assertEqual(response.status_code, 422)
